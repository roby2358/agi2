#!/usr/bin/env python3
"""ex126a: Statistical / Compiled Token-Agnostic Gated Running State.

Tests whether a purely statistical, token-agnostic running situation state:
    g_t = sigmoid(2.0 * idf_norm(w_t) + 2.0 * novelty(e_t, ema_{t-1}) - 3.0)
    s_t = (1 - g_t) * s_{t-1} + g_t * e_t
computed up front from corpus IDF + embedding novelty (no punctuation rules,
no learned gate parameters) makes the situation state causally addressable at
the single final prefix token (`last_tok`) in a 2-layer CoherenceTransformer.
"""

import json
import math
import os
import sys
import time
from itertools import islice
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
EX126 = ROOT.parent
EX125 = EX126.parent / "ex125"
EX124C = EX126.parent / "ex124" / "ex124c"
EX117 = EX126.parent / "ex117"
AGI2_DIR = EX126.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

for p in (EX117, EX125, EX126):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from loop import raw_stories
from coherence_model import TransformerBlock, RMSNorm, precompute_rope
from study import PAIRS, make_filler, encode_ids as encode_one

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
MAX_LEN = 256


def compute_compiled_state(
    ids: torch.Tensor,
    emb_table: torch.Tensor,
    idf_norm: torch.Tensor,
    ema_decay: float = 0.85,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Purely statistical, token-agnostic running state s_t (B, T, E) and gate g_t (B, T, 1)."""
    e = F.embedding(ids, emb_table)  # (B, T, E)
    e_unit = F.normalize(e, dim=-1, eps=1e-6)
    idf = idf_norm[ids]  # (B, T)

    B, T, E = e.shape
    s_list = []
    g_list = []
    s_prev = torch.zeros(B, E, device=e.device, dtype=e.dtype)
    ema_prev = torch.zeros(B, E, device=e.device, dtype=e.dtype)

    for t in range(T):
        et = e[:, t, :]
        eu = e_unit[:, t, :]
        if t == 0:
            nov = torch.ones(B, device=e.device, dtype=e.dtype)
        else:
            ema_u = F.normalize(ema_prev, dim=-1, eps=1e-6)
            nov = (1.0 - (eu * ema_u).sum(dim=-1)).clamp(0.0, 2.0) * 0.5  # in [0, 1]
        gt = torch.sigmoid(2.5 * idf[:, t] + 2.0 * nov - 2.8).unsqueeze(-1)  # (B, 1)
        s_prev = (1.0 - gt) * s_prev + gt * et
        ema_prev = ema_decay * ema_prev + (1.0 - ema_decay) * et
        s_list.append(s_prev)
        g_list.append(gt)

    return torch.stack(s_list, dim=1), torch.stack(g_list, dim=1)


class CompiledStateTransformer(nn.Module):
    def __init__(
        self,
        emb_weight: np.ndarray,
        idf_norm: np.ndarray,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_dim: int = 768,
        n_layers: int = 2,
        max_len: int = 256,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.max_len = max_len
        vocab_size, emb_dim = emb_weight.shape
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.emb.weight.data.copy_(torch.as_tensor(emb_weight, dtype=torch.float32))
        self.emb.weight.requires_grad_(False)
        self.register_buffer("idf_norm", torch.as_tensor(idf_norm, dtype=torch.float32))

        self.in_proj = nn.Linear(emb_dim, d_model)
        self.state_proj = nn.Linear(emb_dim, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        ids: torch.Tensor,
        patch_state: Optional[Tuple[List[int], torch.Tensor]] = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            s, _ = compute_compiled_state(ids, self.emb.weight, self.idf_norm)
        if patch_state is not None:
            pos, repl = patch_state
            s = s.clone()
            s[0, pos, :] = repl

        h = self.drop(self.in_proj(self.emb(ids)) + self.state_proj(s))
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin)
        return self.head(self.ln_f(h))


def pack_sequences(seqs: List[List[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = len(seqs)
    inp = np.zeros((N, MAX_LEN), dtype=np.int64)
    tgt = np.zeros((N, MAX_LEN), dtype=np.int64)
    mask = np.zeros((N, MAX_LEN), dtype=np.bool_)
    for i, s in enumerate(seqs):
        L = min(len(s) - 1, MAX_LEN)
        inp[i, :L] = s[:L]
        tgt[i, :L] = s[1 : L + 1]
        mask[i, :L] = (tgt[i, :L] != 0)
    return inp, tgt, mask


def eval_bpc(net, inp, tgt, mask, total_chars: int, device, batch_size: int = 32) -> float:
    net.eval()
    total_bits = 0.0
    with torch.no_grad():
        for i in range(0, len(inp), batch_size):
            x = torch.from_numpy(inp[i : i + batch_size]).to(device)
            y = torch.from_numpy(tgt[i : i + batch_size]).to(device)
            m = torch.from_numpy(mask[i : i + batch_size]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = net(x).float()
                logits[:, :, 0] = -1e9
                lp = F.log_softmax(logits, dim=-1)
            nll = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1) / math.log(2.0)
            total_bits += float(nll[m].sum().item())
    return total_bits / max(1, total_chars)


def score_cont(net, prefix_ids: List[int], cont_ids: List[int], device, patch_state=None) -> float:
    all_ids = prefix_ids + cont_ids
    if len(all_ids) > net.max_len:
        trim = len(all_ids) - net.max_len
        all_ids = all_ids[trim:]
        start = max(1, len(prefix_ids) - trim)
    else:
        start = len(prefix_ids)
    x = torch.tensor([all_ids[:-1]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = net(x, patch_state=patch_state)[0]
    logits[:, 0] = -1e9
    lp = F.log_softmax(logits, dim=-1)
    return sum(float(lp[pos - 1, all_ids[pos]].item()) for pos in range(start, len(all_ids)) if all_ids[pos] != 0)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = Tokenizer.from_file(str(TOK_PATH))
    with np.load(WEIGHTS_PATH) as bank:
        emb_weight = bank["embedding"].copy()
        vocab = bank["terms"].tolist()
    word_to_id = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    # Load same 10K train + 500 dev stories as ex125
    stories = list(islice(raw_stories(), 10500))
    tr_texts, dv_texts = stories[:10000], stories[10000:10500]
    tr_seqs = [[word_to_id.get(w, 0) for w in tok.encode(t).tokens[:MAX_LEN]] for t in tr_texts]
    tr_seqs = [s for s in tr_seqs if len(s) >= 8]
    dv_seqs = [[word_to_id.get(w, 0) for w in tok.encode(t).tokens[:MAX_LEN]] for t in dv_texts]
    dv_seqs = [s for s in dv_seqs if len(s) >= 8]
    dv_chars = sum(len(t) for t in dv_texts)

    # Compute corpus unigram IDF (normalized to [0, 1]) from training stories
    counts = np.ones(V, dtype=np.float64)
    for s in tr_seqs:
        for wid in s:
            counts[wid] += 1.0
    probs = counts / counts.sum()
    idf = -np.log(probs)
    idf_norm = ((idf - idf.min()) / max(1e-8, idf.max() - idf.min())).astype(np.float32)

    tr_inp, tr_tgt, tr_mask = pack_sequences(tr_seqs)
    dv_inp, dv_tgt, dv_mask = pack_sequences(dv_seqs)

    net = CompiledStateTransformer(emb_weight, idf_norm, d_model=192, n_heads=6, ffn_dim=768, n_layers=2).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"ex126a CompiledStateTransformer: {n_params:,} trainable params on {device}", flush=True)

    # Train 6 epochs (fast, ~35s on RTX 4090)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.01)
    epochs = 6
    batch_size = 64
    total_steps = epochs * ((len(tr_inp) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    for ep in range(1, epochs + 1):
        net.train()
        perm = np.random.permutation(len(tr_inp))
        tot_loss, n_b = 0.0, 0
        for i in range(0, len(tr_inp), batch_size):
            idx = perm[i : i + batch_size]
            x = torch.from_numpy(tr_inp[idx]).to(device)
            y = torch.from_numpy(tr_tgt[idx]).to(device)
            m = torch.from_numpy(tr_mask[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = net(x)
                logits[:, :, 0] = -1e4
                loss = F.cross_entropy(logits[m], y[m])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
            n_b += 1
        if ep in (1, 3, epochs):
            bpc = eval_bpc(net, dv_inp, dv_tgt, dv_mask, dv_chars, device)
            print(f"  ep {ep}/{epochs}: loss={tot_loss/n_b:.4f}  dev_BPC={bpc:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    dev_bpc = eval_bpc(net, dv_inp, dv_tgt, dv_mask, dv_chars, device)

    # Evaluate on ex126 20-pair counterfactual suite + causal patching of s_last!
    net.eval()
    filler32 = make_filler(tok, 32)
    encoded = []
    for fam, hA, hB, cA, cB, neut in PAIRS:
        encoded.append({
            "family": fam,
            "pA": encode_one(tok, word_to_id, hA),
            "pB": encode_one(tok, word_to_id, hB),
            "pA32": encode_one(tok, word_to_id, hA + filler32),
            "pB32": encode_one(tok, word_to_id, hB + filler32),
            "cA": encode_one(tok, word_to_id, cA),
            "cB": encode_one(tok, word_to_id, cB),
            "neut": encode_one(tok, word_to_id, neut),
        })

    # Baseline CF
    cf = {}
    base_d0 = []
    for key, kA, kB in [("d0", "pA", "pB"), ("d32", "pA32", "pB32")]:
        Ds, prefs, boths = [], [], []
        for e in encoded:
            lpAA = score_cont(net, e[kA], e["cA"], device)
            lpAB = score_cont(net, e[kA], e["cB"], device)
            lpBA = score_cont(net, e[kB], e["cA"], device)
            lpBB = score_cont(net, e[kB], e["cB"], device)
            D = (lpAA - lpAB) - (lpBA - lpBB)
            Ds.append(D)
            prefs.append(0.5 * (float(lpAA > lpAB) + float(lpBB > lpBA)))
            boths.append(float((lpAA > lpAB) and (lpBB > lpBA)))
            if key == "d0":
                lp_neut = score_cont(net, e[kA], e["neut"], device)
                base_d0.append({"margin_A": lpAA - lpAB, "margin_B": lpBA - lpBB, "D": D, "lp_neut": lp_neut})
        cf[key] = {"mean_D": round(float(np.mean(Ds)), 4), "pref_acc": round(float(np.mean(prefs)), 4), "both_reverse": round(float(np.mean(boths)), 4)}
        print(f"  CF [{key}]: mean_D={cf[key]['mean_D']:+.4f}  pref_acc={cf[key]['pref_acc']:.3f}  both_reverse={cf[key]['both_reverse']:.3f}")

    # Inspect gate behavior on Pair 0
    with torch.no_grad():
        x0 = torch.tensor([encoded[0]["pA"]], dtype=torch.long, device=device)
        s0, g0 = compute_compiled_state(x0, net.emb.weight, net.idf_norm)
        toks0 = [vocab[i] for i in encoded[0]["pA"]]
        top_g = sorted(zip(toks0, g0[0, :, 0].cpu().tolist()), key=lambda z: z[1], reverse=True)[:8]
        print("  Top-8 gate tokens (Pair 0):", [(t, round(v, 3)) for t, v in top_g])

    # Causal transplantation of s_last (SINGLE TOKEN!) + controls
    rng = torch.Generator(device=device)
    rng.manual_seed(42)
    cache_sA, cache_sB = [], []
    with torch.no_grad():
        for e in encoded:
            sA, _ = compute_compiled_state(torch.tensor([e["pA"]], device=device), net.emb.weight, net.idf_norm)
            sB, _ = compute_compiled_state(torch.tensor([e["pB"]], device=device), net.emb.weight, net.idf_norm)
            cache_sA.append(sA[0])
            cache_sB.append(sB[0])

    print("\n=== ex126a CAUSAL PATCHING OF COMPILED s_last (SINGLE TOKEN) ===")
    patch_res = {}
    for ctrl in ("donor_B", "identity", "random_norm", "unrelated_donor", "reversed"):
        shifts, recs, neut_ds = [], [], []
        for i, e in enumerate(encoded):
            base = base_d0[i]
            LA = len(e["pA"])
            a_last = cache_sA[i][-1:]
            b_last = cache_sB[i][-1:]
            u_last = cache_sB[(i + 5) % len(encoded)][-1:]
            if ctrl == "donor_B":
                repl = b_last
            elif ctrl == "identity":
                repl = a_last
            elif ctrl == "unrelated_donor":
                repl = u_last
            elif ctrl == "reversed":
                repl = a_last - (b_last - a_last)
            elif ctrl == "random_norm":
                diff = b_last - a_last
                noise = torch.randn(diff.shape, generator=rng, device=device, dtype=diff.dtype)
                noise = noise * (diff.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                repl = a_last + noise
            lpA = score_cont(net, e["pA"], e["cA"], device, patch_state=([LA - 1], repl))
            lpB = score_cont(net, e["pA"], e["cB"], device, patch_state=([LA - 1], repl))
            lpN = score_cont(net, e["pA"], e["neut"], device, patch_state=([LA - 1], repl))
            shift = base["margin_A"] - (lpA - lpB)
            shifts.append(shift)
            if base["D"] > 0.5:
                recs.append(shift / base["D"])
            neut_ds.append(lpN - base["lp_neut"])
        patch_res[ctrl] = {
            "mean_shift": round(float(np.mean(shifts)), 4),
            "mean_recovery": round(float(np.mean(recs)), 4) if recs else 0.0,
            "neut_lp_delta": round(float(np.mean(neut_ds)), 4),
        }
        print(f"  {ctrl:16s}: shift={patch_res[ctrl]['mean_shift']:+.3f}  recovery={patch_res[ctrl]['mean_recovery']*100:5.1f}%  neut_dLP={patch_res[ctrl]['neut_lp_delta']:+.3f}")

    out = {
        "model": "ex126a_compiled_state_2L_10K",
        "trainable_params": n_params,
        "dev_bpc": round(dev_bpc, 4),
        "cf": cf,
        "patch_s_last": patch_res,
        "top_gate_tokens_pair0": [(t, round(v, 3)) for t, v in top_g],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {ROOT / 'results.json'} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
