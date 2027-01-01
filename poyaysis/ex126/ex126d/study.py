#!/usr/bin/env python3
"""ex126d: Capacity-Matched Vector-256 vs Matrix-16x16 (DeltaNet & Projected-Delta)
with Four-World Hybrid Reconstruction & Address-Selective Transplantation.

Shared backbone: 2-layer d=192, n_heads=6, ffn=768, W=16 local sliding-window
attention on 10K LittleStories (6 epochs). State channel inserted after Block 0,
with FP32 recurrent state accumulation (M_0 = 0, gate bias = -2.0).

Three arms (all 256 dynamic state coordinates):
  1. vec256      : 256-D diagonal gated vector state
  2. deltanet16  : 16x16 single-head DeltaNet matrix state (unit k, q, v)
  3. projdelta16 : 16x16 single-head Projected-Delta matrix state (unit k, q, v)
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
EX126C = EX126 / "ex126c"
EX125 = EX126.parent / "ex125"
EX124C = EX126.parent / "ex124" / "ex124c"
EX117 = EX126.parent / "ex117"
AGI2_DIR = EX126.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

for p in (EX117, EX125, EX126C, EX126):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from loop import raw_stories
from coherence_model import RMSNorm, precompute_rope
from study import PAIRS, make_filler, encode_ids as encode_one
import importlib.util

# Import LocalTransformerBlock cleanly from ex126c/study.py
_spec = importlib.util.spec_from_file_location("ex126c_mod", str(EX126C / "study.py"))
_ex126c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex126c)
LocalTransformerBlock = _ex126c.LocalTransformerBlock

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
MAX_LEN = 256
WINDOW = 16


# ---------------------------------------------------------------------------
# Four-World Factorial Fixture (8 families x 4 worlds = 32 worlds)
# W00: both open (0, 0) | W10: A resolved, B open (1, 0)
# W01: A open, B resolved (0, 1) | W11: both resolved (1, 1)
# ---------------------------------------------------------------------------
FOUR_WORLD_FIXTURES = [
    {
        "name": "lost_boat_kite",
        "entA": "Lily", "predA": "lost", "entB": "Ben", "predB": "lost",
        "W00": "Lily lost her red boat by the river. Ben lost his blue kite in the park.",
        "W10": "Lily found her red boat by the river. Ben lost his blue kite in the park.",
        "W01": "Lily lost her red boat by the river. Ben found his blue kite in the park.",
        "W11": "Lily found her red boat by the river. Ben found his blue kite in the park.",
        "cA_open": " Lily looked everywhere for her boat.",
        "cA_res":  " Lily was happy to have her boat.",
        "cB_open": " Ben looked everywhere for his kite.",
        "cB_res":  " Ben was happy to have his kite.",
        "neut":    " The sun was warm in the sky.",
    },
    {
        "name": "lost_key_hat",
        "entA": "Sam", "predA": "lost", "entB": "Mia", "predB": "lost",
        "W00": "Sam lost his shiny key in the grass. Mia lost her warm hat on the bench.",
        "W10": "Sam found his shiny key in the grass. Mia lost her warm hat on the bench.",
        "W01": "Sam lost his shiny key in the grass. Mia found her warm hat on the bench.",
        "W11": "Sam found his shiny key in the grass. Mia found her warm hat on the bench.",
        "cA_open": " Sam searched the grass for his key.",
        "cA_res":  " Sam smiled and kept his key.",
        "cB_open": " Mia searched the bench for her hat.",
        "cB_res":  " Mia smiled and wore her hat.",
        "neut":    " Birds sang in the tall trees.",
    },
    {
        "name": "broke_wagon_doll",
        "entA": "Tom", "predA": "broke", "entB": "Anna", "predB": "broke",
        "W00": "Tom broke his wooden wagon on the hill. Anna broke her painted doll at home.",
        "W10": "Tom fixed his wooden wagon on the hill. Anna broke her painted doll at home.",
        "W01": "Tom broke his wooden wagon on the hill. Anna fixed her painted doll at home.",
        "W11": "Tom fixed his wooden wagon on the hill. Anna fixed her painted doll at home.",
        "cA_open": " Tom needed glue to fix his wagon.",
        "cA_res":  " Tom played happily with his wagon.",
        "cB_open": " Anna needed glue to fix her doll.",
        "cB_res":  " Anna played happily with her doll.",
        "neut":    " The afternoon was warm and quiet.",
    },
    {
        "name": "broke_cup_clock",
        "entA": "Leo", "predA": "broke", "entB": "Sara", "predB": "broke",
        "W00": "Leo broke his favorite cup in the kitchen. Sara broke her little clock on the desk.",
        "W10": "Leo fixed his favorite cup in the kitchen. Sara broke her little clock on the desk.",
        "W01": "Leo broke his favorite cup in the kitchen. Sara fixed her little clock on the desk.",
        "W11": "Leo fixed his favorite cup in the kitchen. Sara fixed her little clock on the desk.",
        "cA_open": " Leo was sad about his broken cup.",
        "cA_res":  " Leo was glad his cup worked.",
        "cB_open": " Sara was sad about her broken clock.",
        "cB_res":  " Sara was glad her clock worked.",
        "neut":    " Flowers bloomed beside the path.",
    },
    {
        "name": "hungry_full_1",
        "entA": "Mia", "predA": "hungry", "entB": "Leo", "predB": "hungry",
        "W00": "Mia was very hungry after the walk. Leo was very hungry after the picnic.",
        "W10": "Mia was completely full after the walk. Leo was very hungry after the picnic.",
        "W01": "Mia was very hungry after the walk. Leo was completely full after the picnic.",
        "W11": "Mia was completely full after the walk. Leo was completely full after the picnic.",
        "cA_open": " Mia ran to the kitchen for a snack.",
        "cA_res":  " Mia did not want any more food.",
        "cB_open": " Leo ran to the kitchen for a snack.",
        "cB_res":  " Leo did not want any more food.",
        "neut":    " The sky turned bright orange.",
    },
    {
        "name": "sleepy_awake",
        "entA": "Ben", "predA": "sleepy", "entB": "Anna", "predB": "sleepy",
        "W00": "Ben was very sleepy after the game. Anna was very sleepy after her nap.",
        "W10": "Ben was wide awake after the game. Anna was very sleepy after her nap.",
        "W01": "Ben was very sleepy after the game. Anna was wide awake after her nap.",
        "W11": "Ben was wide awake after the game. Anna was wide awake after her nap.",
        "cA_open": " Ben climbed into his warm bed to sleep.",
        "cA_res":  " Ben ran outside to play some more.",
        "cB_open": " Anna climbed into her warm bed to sleep.",
        "cB_res":  " Anna ran outside to play some more.",
        "neut":    " The clock ticked softly in the hall.",
    },
    {
        "name": "cold_warm",
        "entA": "Tom", "predA": "cold", "entB": "Lucy", "predB": "cold",
        "W00": "Tom was very cold in the snow. Lucy was very cold by the fire.",
        "W10": "Tom was nice and warm in the snow. Lucy was very cold by the fire.",
        "W01": "Tom was very cold in the snow. Lucy was nice and warm by the fire.",
        "W11": "Tom was nice and warm in the snow. Lucy was nice and warm by the fire.",
        "cA_open": " Tom put on his thick coat to warm up.",
        "cA_res":  " Tom took off his heavy coat to rest.",
        "cB_open": " Lucy put on her thick coat to warm up.",
        "cB_res":  " Lucy took off her heavy coat to rest.",
        "neut":    " Soft music played in the room.",
    },
    {
        "name": "lost_ball_bear",
        "entA": "Emma", "predA": "lost", "entB": "Noah", "predB": "lost",
        "W00": "Emma lost her green ball near the pond. Noah lost his brown bear by the gate.",
        "W10": "Emma found her green ball near the pond. Noah lost his brown bear by the gate.",
        "W01": "Emma lost her green ball near the pond. Noah found his brown bear by the gate.",
        "W11": "Emma found her green ball near the pond. Noah found his brown bear by the gate.",
        "cA_open": " Emma looked near the pond for her ball.",
        "cA_res":  " Emma smiled and hugged her ball.",
        "cB_open": " Noah looked by the gate for his bear.",
        "cB_res":  " Noah smiled and hugged his bear.",
        "neut":    " A gentle wind blew across the grass.",
    },
]


class LocalStateTransformer(nn.Module):
    """Unified 2L W=16 local-attention transformer with one of three 256-coord state channels:
      - 'vec256'      : 256-D diagonal gated vector state
      - 'deltanet16'  : 16x16 DeltaNet matrix state (unit k, q, v)
      - 'projdelta16' : 16x16 Projected-Delta matrix state (unit k, q, v)
    """

    def __init__(
        self,
        emb_weight: np.ndarray,
        arm: str,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_dim: int = 768,
        n_layers: int = 2,
        window: int = 16,
        max_len: int = 256,
        dropout: float = 0.10,
    ):
        super().__init__()
        assert arm in ("vec256", "deltanet16", "projdelta16")
        self.arm = arm
        self.max_len = max_len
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

        self.state_ln = RMSNorm(d_model)
        if arm == "vec256":
            self.gate_proj = nn.Linear(d_model, 256)
            nn.init.constant_(self.gate_proj.bias, -2.0)
            self.upd_proj = nn.Linear(d_model, 256)
            self.state_out = nn.Linear(256, d_model)
        else:
            self.dk = 16
            self.dv = 16
            self.k_proj = nn.Linear(d_model, self.dk, bias=False)
            self.q_proj = nn.Linear(d_model, self.dk, bias=False)
            self.v_proj = nn.Linear(d_model, self.dv, bias=False)
            self.beta_proj = nn.Linear(d_model, 1)
            nn.init.constant_(self.beta_proj.bias, -2.0)
            self.state_out = nn.Linear(self.dv, d_model)

        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        idx = torch.arange(max_len)
        diff = idx[:, None] - idx[None, :]
        self.register_buffer("local_mask", (diff >= 0) & (diff < window), persistent=False)

    def run_state(
        self,
        h: torch.Tensor,
        patch_at: Optional[Tuple[int, torch.Tensor]] = None,
        reset_at: Optional[int] = None,
        return_aux: bool = False,
    ):
        """Run recurrent state in FP32 for numerical stability.
        patch_at: (t_idx, replacement_state) applied right after step t_idx so it
                  propagates cleanly through all subsequent continuation steps.
        reset_at: t_idx where state is zeroed right after step t_idx (ablation).
        """
        xn = self.state_ln(h).float()
        B, T, _ = xn.shape

        if self.arm == "vec256":
            g = torch.sigmoid(self.gate_proj(xn))  # (B, T, 256)
            u = torch.tanh(self.upd_proj(xn))      # (B, T, 256)
            s = torch.zeros(B, 256, device=h.device, dtype=torch.float32)
            outs = []
            for t in range(T):
                s = (1.0 - g[:, t, :]) * s + g[:, t, :] * u[:, t, :]
                if reset_at is not None and t == reset_at:
                    s = torch.zeros_like(s)
                if patch_at is not None and t == patch_at[0]:
                    s = s.clone()
                    s[0] = patch_at[1].float()
                outs.append(s)
            readout = torch.stack(outs, dim=1)  # (B, T, 256)
            aux = {"state_last": s.detach(), "g": g.detach(), "u": u.detach()} if return_aux else None
            return readout.to(h.dtype), aux

        # Matrix-16x16 arms (deltanet16 / projdelta16)
        k = F.normalize(self.k_proj(xn), dim=-1, eps=1e-6)  # (B, T, 16)
        q = F.normalize(self.q_proj(xn), dim=-1, eps=1e-6)  # (B, T, 16)
        v = F.normalize(self.v_proj(xn), dim=-1, eps=1e-6)  # (B, T, 16)
        beta = torch.sigmoid(self.beta_proj(xn))            # (B, T, 1)

        M = torch.zeros(B, self.dv, self.dk, device=h.device, dtype=torch.float32)
        outs = []
        for t in range(T):
            kt = k[:, t, :]     # (B, 16)
            vt = v[:, t, :]     # (B, 16)
            bt = beta[:, t, :]  # (B, 1)
            Mk = torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)  # (B, 16)
            if self.arm == "deltanet16":
                err = vt - Mk
            else:
                # Projected-Delta: v_t - (v_t^T M k_t) v_t
                proj_coeff = (vt * Mk).sum(dim=-1, keepdim=True)  # (B, 1)
                err = vt - proj_coeff * vt
            M = M + (bt * err).unsqueeze(-1) * kt.unsqueeze(1)
            if reset_at is not None and t == reset_at:
                M = torch.zeros_like(M)
            if patch_at is not None and t == patch_at[0]:
                M = M.clone()
                M[0] = patch_at[1].float()
            rt = torch.bmm(M, q[:, t, :].unsqueeze(-1)).squeeze(-1)  # (B, 16)
            outs.append(rt)

        readout = torch.stack(outs, dim=1)  # (B, T, 16)
        aux = (
            {"state_last": M.detach(), "k": k.detach(), "q": q.detach(), "v": v.detach(), "beta": beta.detach()}
            if return_aux
            else None
        )
        return readout.to(h.dtype), aux

    def forward(
        self,
        ids: torch.Tensor,
        patch_at: Optional[Tuple[int, torch.Tensor]] = None,
        reset_at: Optional[int] = None,
        return_aux: bool = False,
    ):
        h = self.drop(self.in_proj(self.emb(ids)))
        h = self.blocks[0](h, self.rope_cos, self.rope_sin, self.local_mask)
        r, aux = self.run_state(h, patch_at=patch_at, reset_at=reset_at, return_aux=return_aux)
        r_proj = self.state_out(r)
        if return_aux and aux is not None:
            aux["readout_rms"] = float(r_proj.float().pow(2).mean().sqrt().item())
        h = h + self.drop(r_proj)
        for blk in self.blocks[1:]:
            h = blk(h, self.rope_cos, self.rope_sin, self.local_mask)
        logits = self.head(self.ln_f(h))
        if return_aux:
            return logits, aux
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


def score_cont(net, prefix_ids: List[int], cont_ids: List[int], device, patch_at=None, reset_at=None) -> float:
    all_ids = prefix_ids + cont_ids
    if len(all_ids) > net.max_len:
        trim = len(all_ids) - net.max_len
        all_ids = all_ids[trim:]
        start = max(1, len(prefix_ids) - trim)
    else:
        start = len(prefix_ids)
    x = torch.tensor([all_ids[:-1]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = net(x, patch_at=patch_at, reset_at=reset_at)[0]
    logits[:, 0] = -1e9
    lp = F.log_softmax(logits, dim=-1)
    return sum(float(lp[pos - 1, all_ids[pos]].item()) for pos in range(start, len(all_ids)) if all_ids[pos] != 0)


def find_subtoken_idx(toks: List[str], word: str) -> int:
    w_low = word.lower()
    for i, t in enumerate(toks):
        if w_low in t.lower().replace("Ġ", ""):
            return i
    return 0


def run_arm(arm: str, emb_weight, vocab, word_to_id, tok, tr_pack, dv_pack, dv_chars, device) -> Dict:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    tr_inp, tr_tgt, tr_mask = tr_pack
    dv_inp, dv_tgt, dv_mask = dv_pack

    net = LocalStateTransformer(emb_weight, arm=arm, d_model=192, n_heads=6, ffn_dim=768, n_layers=2, window=WINDOW).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n================ ARM: {arm} ({n_params:,} params) ================", flush=True)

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

    # 1. Standard 20-pair CF suite at d=0, d=32, d=64 + state-reset ablation at d=64
    cf = {}
    for d in (0, 32, 64):
        filler = make_filler(tok, d)
        Ds, prefs, boths, Ds_reset = [], [], [], []
        for _fam, hA, hB, cA, cB, _neut in PAIRS:
            pA = encode_one(tok, word_to_id, hA + filler)
            pB = encode_one(tok, word_to_id, hB + filler)
            icA = encode_one(tok, word_to_id, cA)
            icB = encode_one(tok, word_to_id, cB)
            lpAA = score_cont(net, pA, icA, device)
            lpAB = score_cont(net, pA, icB, device)
            lpBA = score_cont(net, pB, icA, device)
            lpBB = score_cont(net, pB, icB, device)
            D = (lpAA - lpAB) - (lpBA - lpBB)
            Ds.append(D)
            prefs.append(0.5 * (float(lpAA > lpAB) + float(lpBB > lpBA)))
            boths.append(float((lpAA > lpAB) and (lpBB > lpBA)))
            if d == 64:
                rAA = score_cont(net, pA, icA, device, reset_at=len(pA) - 1)
                rAB = score_cont(net, pA, icB, device, reset_at=len(pA) - 1)
                rBA = score_cont(net, pB, icA, device, reset_at=len(pB) - 1)
                rBB = score_cont(net, pB, icB, device, reset_at=len(pB) - 1)
                Ds_reset.append((rAA - rAB) - (rBA - rBB))
        cf[f"d{d}"] = {
            "mean_D": round(float(np.mean(Ds)), 4),
            "pref_acc": round(float(np.mean(prefs)), 4),
            "both_reverse": round(float(np.mean(boths)), 4),
        }
        if d == 64:
            cf["d64_state_reset_mean_D"] = round(float(np.mean(Ds_reset)), 4)
        print(f"  CF [d{d}]: mean_D={cf[f'd{d}']['mean_D']:+.4f}  pref_acc={cf[f'd{d}']['pref_acc']:.3f}  both_rev={cf[f'd{d}']['both_reverse']:.3f}", flush=True)
    print(f"  CF [d64 state-reset ablation]: mean_D={cf['d64_state_reset_mean_D']:+.4f}", flush=True)

    # 2. Four-World Hybrid Reconstruction at d=64 (strictly beyond 2*W=32!)
    filler64 = make_filler(tok, 64)
    rng = torch.Generator(device=device)
    rng.manual_seed(123)

    # Cache W00, W10, W01, W11 natural margins and states
    fw_cache = []
    geom_same, geom_cross = [], []
    frob_norms, eff_ranks, readout_rms_list, gate_means = [], [], [], []

    for fx in FOUR_WORLD_FIXTURES:
        entry = {"name": fx["name"]}
        for wkey in ("W00", "W10", "W01", "W11"):
            pids = encode_one(tok, word_to_id, fx[wkey] + filler64)
            entry[f"p_{wkey}"] = pids
            with torch.no_grad():
                _, aux = net(torch.tensor([pids], device=device), return_aux=True)
            entry[f"aux_{wkey}"] = aux
        for ckey in ("cA_open", "cA_res", "cB_open", "cB_res", "neut"):
            entry[ckey] = encode_one(tok, word_to_id, fx[ckey])

        # Natural margins m_i = lp(res) - lp(open)
        for wkey in ("W00", "W10", "W01", "W11"):
            p = entry[f"p_{wkey}"]
            entry[f"mA_{wkey}"] = score_cont(net, p, entry["cA_res"], device) - score_cont(net, p, entry["cA_open"], device)
            entry[f"mB_{wkey}"] = score_cont(net, p, entry["cB_res"], device) - score_cont(net, p, entry["cB_open"], device)
        entry["neut_W00"] = score_cont(net, entry["p_W00"], entry["neut"], device)

        # Find entity & predicate token indices in W00
        toks_W00 = [vocab[i] for i in entry["p_W00"]]
        entry["idx_entA"] = find_subtoken_idx(toks_W00, fx["entA"])
        entry["idx_predA"] = find_subtoken_idx(toks_W00, fx["predA"])
        entry["idx_entB"] = find_subtoken_idx(toks_W00, fx["entB"])
        # Clause A ends at first '.'
        dot_idx = next((i for i, t in enumerate(toks_W00) if "." in t), entry["idx_entB"] - 1)
        entry["clauseA_end"] = max(entry["idx_entA"], dot_idx)

        aux00 = entry["aux_W00"]
        readout_rms_list.append(aux00["readout_rms"])
        if arm == "vec256":
            gate_means.append(float(aux00["g"].mean().item()))
            frob_norms.append(float(aux00["state_last"][0].norm().item()))
        else:
            gate_means.append(float(aux00["beta"].mean().item()))
            M00 = aux00["state_last"][0]
            frob_norms.append(float(M00.norm().item()))
            sv = torch.linalg.svdvals(M00)
            p_sv = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-12)
            eff_ranks.append(float(torch.exp(-(p_sv * p_sv.clamp_min(1e-12).log()).sum()).item()))
            # Geometry: same-entity key similarity (W00 vs W11) vs cross-entity (entA vs entB in W00)
            kA0 = aux00["k"][0, entry["idx_entA"]]
            kB0 = aux00["k"][0, entry["idx_entB"]]
            kA1 = entry["aux_W11"]["k"][0, entry["idx_entA"]]
            geom_same.append(float((kA0 * kA1).sum().item()))
            geom_cross.append(float((kA0 * kB0).sum().item()))
        fw_cache.append(entry)

    # Natural hybrid reference shifts: W10 - W00 (target A should shift, B should stay ~0)
    nat_dA = float(np.mean([e["mA_W10"] - e["mA_W00"] for e in fw_cache]))
    nat_dB = float(np.mean([abs(e["mB_W10"] - e["mB_W00"]) for e in fw_cache]))
    print(f"  Four-World natural hybrid W10-W00 (d=64): target_dA={nat_dA:+.4f}  |collat_dB|={nat_dB:.4f}", flush=True)

    # Run selective & control interventions on W00 -> target W10 (Lily-only flip!)
    interventions = (
        ["whole_state", "mention_key", "predicate_key", "clause_key", "wrong_ent_key", "random_key", "unrelated_donor", "reversed_mention"]
        if arm != "vec256"
        else ["whole_state", "mention_dir", "random_dir", "unrelated_donor", "reversed_whole"]
    )

    fw_results = {
        "natural_W10_minus_W00": {"target_dA": round(nat_dA, 4), "abs_collat_dB": round(nat_dB, 4)},
        "interventions": {},
    }

    for iv in interventions:
        dA_list, abs_dB_list, neut_list = [], [], []
        for idx_f, e in enumerate(fw_cache):
            S00 = e["aux_W00"]["state_last"][0]
            S11 = e["aux_W11"]["state_last"][0]
            SU = fw_cache[(idx_f + 3) % len(fw_cache)]["aux_W11"]["state_last"][0]
            t_patch = len(e["p_W00"]) - 1

            if arm == "vec256":
                if iv == "whole_state":
                    S_new = S11
                elif iv == "unrelated_donor":
                    S_new = SU
                elif iv == "reversed_whole":
                    S_new = S00 - (S11 - S00)
                elif iv == "mention_dir":
                    u_ent = F.normalize(e["aux_W00"]["u"][0, e["idx_entA"]], dim=-1, eps=1e-6)
                    S_new = S00 + torch.dot(S11 - S00, u_ent) * u_ent
                elif iv == "random_dir":
                    r_u = F.normalize(torch.randn(256, generator=rng, device=device), dim=-1, eps=1e-6)
                    S_new = S00 + torch.dot(S11 - S00, r_u) * r_u
            else:
                if iv == "whole_state":
                    S_new = S11
                elif iv == "unrelated_donor":
                    S_new = SU
                else:
                    if iv in ("mention_key", "reversed_mention"):
                        ki = e["aux_W00"]["k"][0, e["idx_entA"]]
                    elif iv == "predicate_key":
                        ki = e["aux_W00"]["k"][0, e["idx_predA"]]
                    elif iv == "clause_key":
                        ks = e["aux_W00"]["k"][0, : e["clauseA_end"] + 1]
                        bs = e["aux_W00"]["beta"][0, : e["clauseA_end"] + 1]
                        ki = F.normalize((ks * bs).sum(dim=0), dim=-1, eps=1e-6)
                    elif iv == "wrong_ent_key":
                        ki = e["aux_W00"]["k"][0, e["idx_entB"]]
                    elif iv == "random_key":
                        ki = F.normalize(torch.randn(16, generator=rng, device=device), dim=-1, eps=1e-6)
                    # Rank-1 address-selective transplant: M' = M00 +/- (M11 - M00) k_i k_i^T
                    delta_col = torch.mv(S11 - S00, ki)  # (16,)
                    sign = -1.0 if iv == "reversed_mention" else 1.0
                    S_new = S00 + sign * torch.outer(delta_col, ki)

            mA_new = score_cont(net, e["p_W00"], e["cA_res"], device, patch_at=(t_patch, S_new)) - score_cont(
                net, e["p_W00"], e["cA_open"], device, patch_at=(t_patch, S_new)
            )
            mB_new = score_cont(net, e["p_W00"], e["cB_res"], device, patch_at=(t_patch, S_new)) - score_cont(
                net, e["p_W00"], e["cB_open"], device, patch_at=(t_patch, S_new)
            )
            n_new = score_cont(net, e["p_W00"], e["neut"], device, patch_at=(t_patch, S_new))

            dA_list.append(mA_new - e["mA_W00"])
            abs_dB_list.append(abs(mB_new - e["mB_W00"]))
            neut_list.append(n_new - e["neut_W00"])

        res = {
            "target_dA": round(float(np.mean(dA_list)), 4),
            "abs_collat_dB": round(float(np.mean(abs_dB_list)), 4),
            "neut_dLP": round(float(np.mean(neut_list)), 4),
        }
        fw_results["interventions"][iv] = res
        print(f"    {iv:18s}: target_dA={res['target_dA']:+.4f}  |collat_dB|={res['abs_collat_dB']:.4f}  neut_dLP={res['neut_dLP']:+.4f}", flush=True)

    diag = {
        "gate_mean": round(float(np.mean(gate_means)), 4),
        "state_frob_norm": round(float(np.mean(frob_norms)), 4),
        "readout_rms": round(float(np.mean(readout_rms_list)), 4),
    }
    if arm != "vec256":
        diag["eff_rank"] = round(float(np.mean(eff_ranks)), 2)
        diag["key_cos_same_ent"] = round(float(np.mean(geom_same)), 4)
        diag["key_cos_cross_ent"] = round(float(np.mean(geom_cross)), 4)
    print(f"  Diagnostics: {diag}", flush=True)

    return {
        "arm": arm,
        "trainable_params": n_params,
        "dev_bpc": round(dev_bpc, 4),
        "cf": cf,
        "four_world_d64": fw_results,
        "diagnostics": diag,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    t0 = time.time()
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

    tr_pack = pack_sequences(tr_seqs)
    dv_pack = pack_sequences(dv_seqs)

    all_res = {}
    for arm in ("vec256", "deltanet16", "projdelta16"):
        all_res[arm] = run_arm(arm, emb_weight, vocab, word_to_id, tok, tr_pack, dv_pack, dv_chars, device)

    out = {"window": WINDOW, "arms": all_res, "total_elapsed_s": round(time.time() - t0, 2)}
    out_path = ROOT / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {out['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
