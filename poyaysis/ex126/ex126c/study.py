#!/usr/bin/env python3
"""ex126c: Local-Window Attention (W=16) + Learned 64-D Gated Running-State Channel.

Identical to ex126b (2L, d=192, d_state=64, 10K stories, 6 epochs), except
causal self-attention is restricted to a sliding local window of W=16 tokens.
Local syntax uses attention; anything beyond 16 tokens MUST travel through the
token-agnostic gated running state s_t.

Tests causal patching of the single 64-D vector s_last at both d=0 and d=32.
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
from coherence_model import RMSNorm, precompute_rope, apply_rope
from study import PAIRS, make_filler, encode_ids as encode_one

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
MAX_LEN = 256
WINDOW = 16


class LocalCausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 16, dropout: float = 0.10):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask[:T, :T], dropout_p=drop_p, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class LocalTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, window: int = 16, dropout: float = 0.10):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = LocalCausalSelfAttention(d_model, n_heads, window=window, dropout=dropout)
        self.ln2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        a = self.drop(self.attn(self.ln1(x), cos, sin, attn_mask))
        u = x + a
        m = self.drop(self.fc2(F.gelu(self.fc1(self.ln2(u)))))
        return u + m


class LocalWindowGatedStateTransformer(nn.Module):
    def __init__(
        self,
        emb_weight: np.ndarray,
        d_model: int = 192,
        d_state: int = 64,
        n_heads: int = 6,
        ffn_dim: int = 768,
        n_layers: int = 2,
        window: int = 16,
        max_len: int = 256,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.max_len = max_len
        self.d_state = d_state
        self.window = window
        vocab_size, emb_dim = emb_weight.shape
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.emb.weight.data.copy_(torch.as_tensor(emb_weight, dtype=torch.float32))
        self.emb.weight.requires_grad_(False)

        self.in_proj = nn.Linear(emb_dim, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [LocalTransformerBlock(d_model, n_heads, ffn_dim, window=window, dropout=dropout) for _ in range(n_layers)]
        )

        # Content-addressed gated running-state channel (inserted after Block 0)
        self.state_ln = RMSNorm(d_model)
        self.gate_proj = nn.Linear(d_model, d_state)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        self.upd_proj = nn.Linear(d_model, d_state)
        self.state_out = nn.Linear(d_state, d_model)

        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Precompute sliding local causal mask: True = allowed
        idx = torch.arange(max_len)
        diff = idx[:, None] - idx[None, :]
        local_mask = (diff >= 0) & (diff < window)
        self.register_buffer("local_mask", local_mask, persistent=False)

    def run_state_channel(
        self,
        h: torch.Tensor,
        patch_state: Optional[Tuple[List[int], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xn = self.state_ln(h)
        g = torch.sigmoid(self.gate_proj(xn))
        u = torch.tanh(self.upd_proj(xn))
        B, T, D = g.shape
        s_prev = torch.zeros(B, D, device=h.device, dtype=h.dtype)
        s_list = []
        for t in range(T):
            s_prev = (1.0 - g[:, t, :]) * s_prev + g[:, t, :] * u[:, t, :]
            if patch_state is not None and t in patch_state[0]:
                idx = patch_state[0].index(t)
                s_prev = s_prev.clone()
                s_prev[0] = patch_state[1][idx]
            s_list.append(s_prev)
        return torch.stack(s_list, dim=1), g

    def forward(
        self,
        ids: torch.Tensor,
        patch_state: Optional[Tuple[List[int], torch.Tensor]] = None,
        return_state: bool = False,
    ):
        h = self.drop(self.in_proj(self.emb(ids)))
        h = self.blocks[0](h, self.rope_cos, self.rope_sin, self.local_mask)
        s, g = self.run_state_channel(h, patch_state=patch_state)
        h = h + self.drop(self.state_out(s))
        for blk in self.blocks[1:]:
            h = blk(h, self.rope_cos, self.rope_sin, self.local_mask)
        logits = self.head(self.ln_f(h))
        if return_state:
            return logits, s, g
        return logits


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


def run_patch_eval(net, encoded, keyA, keyB, base_list, device, rng):
    cache_sA, cache_sB = [], []
    with torch.no_grad():
        for e in encoded:
            _, sA, _ = net(torch.tensor([e[keyA]], device=device), return_state=True)
            _, sB, _ = net(torch.tensor([e[keyB]], device=device), return_state=True)
            cache_sA.append(sA[0])
            cache_sB.append(sB[0])

    patch_res = {}
    for ctrl in ("donor_B", "identity", "random_norm", "unrelated_donor", "reversed"):
        shifts, recs, neut_ds = [], [], []
        for i, e in enumerate(encoded):
            base = base_list[i]
            LA = len(e[keyA])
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
            lpA = score_cont(net, e[keyA], e["cA"], device, patch_state=([LA - 1], repl))
            lpB = score_cont(net, e[keyA], e["cB"], device, patch_state=([LA - 1], repl))
            lpN = score_cont(net, e[keyA], e["neut"], device, patch_state=([LA - 1], repl))
            shift = base["margin_A"] - (lpA - lpB)
            shifts.append(shift)
            if base["D"] > 0.2:
                recs.append(shift / base["D"])
            neut_ds.append(lpN - base["lp_neut"])
        patch_res[ctrl] = {
            "mean_shift": round(float(np.mean(shifts)), 4),
            "mean_recovery": round(float(np.mean(recs)), 4) if recs else 0.0,
            "neut_lp_delta": round(float(np.mean(neut_ds)), 4),
        }
        print(f"  {ctrl:16s}: shift={patch_res[ctrl]['mean_shift']:+.3f}  recovery={patch_res[ctrl]['mean_recovery']*100:5.1f}%  neut_dLP={patch_res[ctrl]['neut_lp_delta']:+.3f}")
    return patch_res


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

    stories = list(islice(raw_stories(), 10500))
    tr_texts, dv_texts = stories[:10000], stories[10000:10500]
    tr_seqs = [[word_to_id.get(w, 0) for w in tok.encode(t).tokens[:MAX_LEN]] for t in tr_texts]
    tr_seqs = [s for s in tr_seqs if len(s) >= 8]
    dv_seqs = [[word_to_id.get(w, 0) for w in tok.encode(t).tokens[:MAX_LEN]] for t in dv_texts]
    dv_seqs = [s for s in dv_seqs if len(s) >= 8]
    dv_chars = sum(len(t) for t in dv_texts)

    tr_inp, tr_tgt, tr_mask = pack_sequences(tr_seqs)
    dv_inp, dv_tgt, dv_mask = pack_sequences(dv_seqs)

    net = LocalWindowGatedStateTransformer(
        emb_weight, d_model=192, d_state=64, n_heads=6, ffn_dim=768, n_layers=2, window=WINDOW
    ).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"ex126c LocalWindow(W={WINDOW})+GatedState(64D): {n_params:,} trainable params on {device}", flush=True)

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

    cf = {}
    base_by_dist = {}
    for key, kA, kB in [("d0", "pA", "pB"), ("d32", "pA32", "pB32")]:
        Ds, prefs, boths, blist = [], [], [], []
        for e in encoded:
            lpAA = score_cont(net, e[kA], e["cA"], device)
            lpAB = score_cont(net, e[kA], e["cB"], device)
            lpBA = score_cont(net, e[kB], e["cA"], device)
            lpBB = score_cont(net, e[kB], e["cB"], device)
            lpN = score_cont(net, e[kA], e["neut"], device)
            D = (lpAA - lpAB) - (lpBA - lpBB)
            Ds.append(D)
            prefs.append(0.5 * (float(lpAA > lpAB) + float(lpBB > lpBA)))
            boths.append(float((lpAA > lpAB) and (lpBB > lpBA)))
            blist.append({"margin_A": lpAA - lpAB, "margin_B": lpBA - lpBB, "D": D, "lp_neut": lpN})
        cf[key] = {"mean_D": round(float(np.mean(Ds)), 4), "pref_acc": round(float(np.mean(prefs)), 4), "both_reverse": round(float(np.mean(boths)), 4)}
        base_by_dist[key] = blist
        print(f"  CF [{key}]: mean_D={cf[key]['mean_D']:+.4f}  pref_acc={cf[key]['pref_acc']:.3f}  both_reverse={cf[key]['both_reverse']:.3f}")

    with torch.no_grad():
        x0 = torch.tensor([encoded[0]["pA"]], dtype=torch.long, device=device)
        _, _, g0 = net(x0, return_state=True)
        g_mean = g0[0].mean(dim=-1).cpu().tolist()
        toks0 = [vocab[i] for i in encoded[0]["pA"]]
        top_g = sorted(zip(toks0, g_mean), key=lambda z: z[1], reverse=True)[:8]
        print("  Top-8 learned gate tokens (Pair 0):", [(t, round(v, 3)) for t, v in top_g])

    rng = torch.Generator(device=device)
    rng.manual_seed(42)
    print("\n=== ex126c CAUSAL PATCHING OF s_last AT d=0 (SINGLE 64-D VECTOR) ===")
    patch_d0 = run_patch_eval(net, encoded, "pA", "pB", base_by_dist["d0"], device, rng)
    print("\n=== ex126c CAUSAL PATCHING OF s_last AT d=32 (BEYOND W=16 WINDOW!) ===")
    patch_d32 = run_patch_eval(net, encoded, "pA32", "pB32", base_by_dist["d32"], device, rng)

    out = {
        "model": f"ex126c_localW{WINDOW}_gated64_2L_10K",
        "window": WINDOW,
        "trainable_params": n_params,
        "dev_bpc": round(dev_bpc, 4),
        "cf": cf,
        "patch_s_last_d0": patch_d0,
        "patch_s_last_d32": patch_d32,
        "top_gate_tokens_pair0": [(t, round(v, 3)) for t, v in top_g],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {ROOT / 'results.json'} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
