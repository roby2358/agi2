#!/usr/bin/env python3
"""ex128c: Combining H_hybrid (Slow State + Fast Displacement) with ex126e Compiled-Code Matrix State.

All 7 arms share ONE identical backbone (frozen compiled emb_weight from ex124c weights_bpe.npz,
2L d=192 W=16, 10K LittleStories, 5 epochs, exact scored-token BPT + exact scored-char BPC):
  A_H_hybrid    : H_hybrid alone (256 recurrent coords)
  B_mat_indep   : Compiled Projected-Delta-16 alone (independent routing, 256 coords)
  C_mat_tied    : Compiled Projected-Delta-16 alone (tied W_K addressing, 256 coords)
  D_mat_H_indep : Matrix + H_hybrid parallel (independent routing, 512 coords)
  E_mat_H_tied  : Matrix + H_hybrid parallel (tied W_K addressing, 512 coords)
  F_mat_G_tied  : Matrix + G_multi_state parallel (tied W_K addressing, 512 coords)
  G_H_wide512   : H_hybrid widened to 512 coords (capacity control)

Evaluates BPT/BPC, CF d0/d32/d64, counterfactual D_pivot, local post-pivot NLL,
and Triple Dissociation resets (Matrix / Slow / Fast / Pairwise / All) with W=16 washout
reset on CF d64 and immediate reset on D_pivot & post-pivot NLL.
"""

import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
EX128 = ROOT.parent
AGI2_DIR = EX128.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

EX124C = EX128.parent / "ex124" / "ex124c"
EX125 = EX128.parent / "ex125"
EX126 = EX128.parent / "ex126"
sys.path.insert(0, str(EX125))
from coherence_model import RMSNorm, apply_rope, precompute_rope


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ex126_mod = _load_mod("ex126_study", EX126 / "study.py")
PAIRS = ex126_mod.PAIRS
FILLER = ex126_mod.FILLER_SENTENCES

ex128a_mod = _load_mod("ex128a_study", EX128 / "ex128a" / "study.py")
PIVOT_PAIRS = ex128a_mod.PIVOT_PAIRS


def compile_identity_codes(train_seqs: List[List[int]], vocab_size: int, dk: int = 16, sweeps: int = 4, seed: int = 42) -> np.ndarray:
    """Zero-gradient interference compiler from ex126e:
    Minimizes sum_{i<j} C_{ij} (c_i^T c_j)^2 via coordinate-wise min-eigenvector sweeps.
    """
    rng = np.random.default_rng(seed)
    # Build story-level co-occurrence among distinct tokens (weighted by IDF to focus on content)
    df = np.zeros(vocab_size, dtype=np.float64)
    for seq in train_seqs:
        for t in set(seq):
            if 0 <= t < vocab_size:
                df[t] += 1.0
    N = len(train_seqs)
    idf = np.log((N + 1.0) / (df + 1.0)) + 1.0

    # Sparse adjacency list of top co-occurring pairs
    cooc = Counter()
    for seq in train_seqs:
        uniq = sorted(set(t for t in seq if 0 <= t < vocab_size and df[t] < 0.35 * N))
        # Cap per story for speed
        if len(uniq) > 40:
            uniq = sorted(uniq, key=lambda x: -idf[x])[:40]
        for a_i in range(len(uniq)):
            ta = uniq[a_i]
            for b_i in range(a_i + 1, len(uniq)):
                tb = uniq[b_i]
                cooc[(ta, tb)] += 1.0

    adj: List[List[Tuple[int, float]]] = [[] for _ in range(vocab_size)]
    for (ta, tb), cnt in cooc.items():
        if cnt >= 2:
            w = cnt * idf[ta] * idf[tb]
            adj[ta].append((tb, w))
            adj[tb].append((ta, w))

    C = rng.standard_normal((vocab_size, dk)).astype(np.float64)
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12

    for _ in range(sweeps):
        for i in range(vocab_size):
            nbrs = adj[i]
            if not nbrs:
                continue
            G = np.zeros((dk, dk), dtype=np.float64)
            for j, w in nbrs:
                cj = C[j]
                G += w * np.outer(cj, cj)
            vals, vecs = np.linalg.eigh(G)
            C[i] = vecs[:, 0]
            C[i] /= np.linalg.norm(C[i]) + 1e-12

    return C.astype(np.float32)


class LocalCausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 16, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        diff = pos[:, None] - pos[None, :]
        mask = (diff >= 0) & (diff < self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class LocalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, window: int = 16, dropout: float = 0.05):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = LocalCausalAttention(d_model, n_heads, window=window, dropout=dropout)
        self.ln2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), cos, sin))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


def ema_scan(u: torch.Tensor, rho: float, reset_pos: Optional[int] = None) -> torch.Tensor:
    B, T, D = u.shape
    out = []
    m = torch.zeros(B, D, device=u.device, dtype=u.dtype)
    one_m = 1.0 - rho
    for t in range(T):
        if reset_pos is not None and t == reset_pos:
            m = torch.zeros_like(m)
        m = rho * m + one_m * u[:, t, :]
        out.append(m)
    return torch.stack(out, dim=1)


class ProjDelta16Branch(nn.Module):
    """Compiled-code Projected-Delta-16 associative matrix branch (256 coords = 16x16)."""

    def __init__(self, d_model: int, id_codes: np.ndarray, tied_routing: bool = False, window: int = 16, d_route: int = 32):
        super().__init__()
        self.dk = id_codes.shape[1]
        self.window = window
        self.tied_routing = tied_routing
        self.d_route = d_route
        self.register_buffer("id_codes", torch.as_tensor(id_codes, dtype=torch.float32))

        self.ln = RMSNorm(d_model)
        self.rq_write = nn.Linear(d_model, d_route, bias=False)
        self.rq_read = nn.Linear(d_model, d_route, bias=False)
        self.rk_shared = nn.Linear(d_model, d_route, bias=False)
        if not tied_routing:
            self.rk_read = nn.Linear(d_model, d_route, bias=False)

        self.v_proj = nn.Linear(d_model, self.dk, bias=False)
        self.beta_proj = nn.Linear(d_model, 1)
        nn.init.constant_(self.beta_proj.bias, -2.0)
        self.out_ln = RMSNorm(self.dk)
        self.out_proj = nn.Linear(self.dk, d_model, bias=False)

    def _route(self, xn: torch.Tensor, ids: torch.Tensor, rq: nn.Linear, rk: nn.Linear) -> torch.Tensor:
        B, T, _ = xn.shape
        q = rq(xn)
        k = rk(xn)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_route)
        pos = torch.arange(T, device=xn.device)
        diff = pos[:, None] - pos[None, :]
        mask = (diff >= 0) & (diff < self.window)
        scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        alpha = F.softmax(scores, dim=-1)
        c = self.id_codes[ids]  # (B, T, dk)
        routed = torch.matmul(alpha, c)
        return F.normalize(routed, dim=-1, eps=1e-6)

    def forward(self, h: torch.Tensor, ids: torch.Tensor, reset_pos: Optional[int] = None) -> torch.Tensor:
        xn = self.ln(h)
        k = self._route(xn, ids, self.rq_write, self.rk_shared)
        rk_r = self.rk_shared if self.tied_routing else self.rk_read
        q = self._route(xn, ids, self.rq_read, rk_r)
        v = F.normalize(self.v_proj(xn), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.beta_proj(xn))  # (B, T, 1)

        B, T, _ = xn.shape
        M = torch.zeros(B, self.dk, self.dk, device=xn.device, dtype=xn.dtype)
        reads = []
        for t in range(T):
            if reset_pos is not None and t == reset_pos:
                M = torch.zeros_like(M)
            kt = k[:, t, :]  # (B, dk)
            qt = q[:, t, :]
            vt = v[:, t, :]
            bt = beta[:, t, :]  # (B, 1)
            # Read before write
            rt = torch.bmm(M, qt.unsqueeze(-1)).squeeze(-1)
            reads.append(rt)
            # Projected-Delta update: M <- M + bt * [vt - (vt^T M kt) vt] kt^T
            mk = torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)  # (B, dk)
            proj_scalar = (vt * mk).sum(dim=-1, keepdim=True)  # (B, 1)
            delta_v = vt - proj_scalar * vt
            M = M + bt.unsqueeze(-1) * torch.bmm(delta_v.unsqueeze(-1), kt.unsqueeze(1))

        R = torch.stack(reads, dim=1)
        return self.out_proj(self.out_ln(R))


class DualEMABranch(nn.Module):
    """Dual-timescale EMA branch: H_hybrid (Fast Disp 0.75 + Slow State 0.98) or G_multi_state (State 0.75 + State 0.98)."""

    def __init__(self, d_model: int, ch_dim: int = 128, fast_mode: str = "disp", slow_mode: str = "state"):
        super().__init__()
        self.fast_mode = fast_mode
        self.slow_mode = slow_mode
        self.ln = RMSNorm(d_model)
        self.w_fast = nn.Linear(d_model, ch_dim, bias=False)
        self.w_slow = nn.Linear(d_model, ch_dim, bias=False)
        self.ln_fast = RMSNorm(ch_dim)
        self.ln_slow = RMSNorm(ch_dim)
        self.gate = nn.Linear(d_model, ch_dim)
        self.out_proj = nn.Linear(2 * ch_dim, d_model, bias=False)

    def forward(self, h: torch.Tensor, reset_fast: Optional[int] = None, reset_slow: Optional[int] = None) -> torch.Tensor:
        x = self.ln(h)
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]

        in_f = dx if self.fast_mode == "disp" else x
        in_s = dx if self.slow_mode == "disp" else x
        u_f = torch.tanh(self.w_fast(in_f))
        u_s = torch.tanh(self.w_slow(in_s))

        c_f = self.ln_fast(ema_scan(u_f, 0.75, reset_pos=reset_fast))
        c_s = self.ln_slow(ema_scan(u_s, 0.98, reset_pos=reset_slow))
        g = torch.sigmoid(self.gate(x))
        mixed = torch.cat([g * c_f, (1.0 - g) * c_s], dim=-1)
        return self.out_proj(mixed)


class CombinedLM(nn.Module):
    def __init__(self, emb_weight: np.ndarray, id_codes: np.ndarray, arm: str, d_model: int = 192, n_heads: int = 6, ffn_dim: int = 512, window: int = 16, max_len: int = 256):
        super().__init__()
        self.arm = arm
        vocab_size, emb_dim = emb_weight.shape
        self.vocab_size = vocab_size

        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.emb.weight.data.copy_(torch.as_tensor(emb_weight, dtype=torch.float32))
        self.emb.weight.requires_grad_(False)
        self.in_proj = nn.Linear(emb_dim, d_model)

        self.blk0 = LocalBlock(d_model, n_heads, ffn_dim, window=window)

        self.mat_branch: Optional[ProjDelta16Branch] = None
        self.ema_branch: Optional[DualEMABranch] = None

        if arm == "A_H_hybrid":
            self.ema_branch = DualEMABranch(d_model, ch_dim=128, fast_mode="disp", slow_mode="state")
        elif arm == "B_mat_indep":
            self.mat_branch = ProjDelta16Branch(d_model, id_codes, tied_routing=False, window=window)
        elif arm == "C_mat_tied":
            self.mat_branch = ProjDelta16Branch(d_model, id_codes, tied_routing=True, window=window)
        elif arm == "D_mat_H_indep":
            self.mat_branch = ProjDelta16Branch(d_model, id_codes, tied_routing=False, window=window)
            self.ema_branch = DualEMABranch(d_model, ch_dim=128, fast_mode="disp", slow_mode="state")
        elif arm == "E_mat_H_tied":
            self.mat_branch = ProjDelta16Branch(d_model, id_codes, tied_routing=True, window=window)
            self.ema_branch = DualEMABranch(d_model, ch_dim=128, fast_mode="disp", slow_mode="state")
        elif arm == "F_mat_G_tied":
            self.mat_branch = ProjDelta16Branch(d_model, id_codes, tied_routing=True, window=window)
            self.ema_branch = DualEMABranch(d_model, ch_dim=128, fast_mode="state", slow_mode="state")
        elif arm == "G_H_wide512":
            self.ema_branch = DualEMABranch(d_model, ch_dim=256, fast_mode="disp", slow_mode="state")
        else:
            raise ValueError(f"Unknown arm: {arm}")

        self.blk1 = LocalBlock(d_model, n_heads, ffn_dim, window=window)
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(
        self,
        x_ids: torch.Tensor,
        reset_mat: Optional[int] = None,
        reset_fast: Optional[int] = None,
        reset_slow: Optional[int] = None,
    ) -> torch.Tensor:
        x = self.in_proj(self.emb(x_ids))
        x = self.blk0(x, self.cos, self.sin)
        delta = torch.zeros_like(x)
        if self.mat_branch is not None:
            delta = delta + self.mat_branch(x, x_ids, reset_pos=reset_mat)
        if self.ema_branch is not None:
            delta = delta + self.ema_branch(x, reset_fast=reset_fast, reset_slow=reset_slow)
        x = x + delta
        x = self.blk1(x, self.cos, self.sin)
        return self.head(self.ln_f(x))


def encode_compact(tok, w2i: Dict[str, int], text: str, max_len: int = 250) -> List[int]:
    return [w2i.get(w, 0) for w in tok.encode(text).tokens[:max_len]]


def score_cont(model, tok, w2i, device, prefix: str, cont: str, reset_mat=None, reset_fast=None, reset_slow=None):
    p_ids = encode_compact(tok, w2i, prefix, max_len=200)
    c_ids = encode_compact(tok, w2i, cont, max_len=50)
    ids = (p_ids + c_ids)[:250]
    p_len = len(p_ids)
    x_ids = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x_ids, reset_mat=reset_mat, reset_fast=reset_fast, reset_slow=reset_slow)
    logp = F.log_softmax(logits[0], dim=-1)
    lps = [logp[i - 1, ids[i]].item() for i in range(p_len, len(ids))]
    return sum(lps), -sum(lps) / max(len(lps), 1)


def evaluate_arm(model, tok, w2i, V, val_seqs, device, do_triple: bool = False):
    model.eval()
    # 1. Exact BPT and exact scored-char BPC
    total_nats = 0.0
    total_toks = 0
    total_chars = 0
    with torch.no_grad():
        for ids, n_chars in val_seqs:
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits = model(x)
            total_nats += F.cross_entropy(logits.view(-1, V), y.view(-1), reduction="sum").item()
            total_toks += len(ids) - 1
            total_chars += n_chars
    bpt = (total_nats / math.log(2.0)) / max(total_toks, 1)
    bpc = (total_nats / math.log(2.0)) / max(total_chars, 1)

    # 2. Counterfactual CF d0, d32, d64 (and washout resets if do_triple)
    cf_res = {}
    with torch.no_grad():
        for d_name, n_fill in [("d0", 0), ("d32", 4), ("d64", 8)]:
            filler_str = (" " + " ".join(FILLER[:n_fill])) if n_fill > 0 else ""
            ds = []
            for _, hA, hB, cA, cB, _ in PAIRS:
                sAA, _ = score_cont(model, tok, w2i, device, hA + filler_str, cA)
                sAB, _ = score_cont(model, tok, w2i, device, hA + filler_str, cB)
                sBA, _ = score_cont(model, tok, w2i, device, hB + filler_str, cA)
                sBB, _ = score_cont(model, tok, w2i, device, hB + filler_str, cB)
                ds.append((sAA - sAB) + (sBB - sBA))
            cf_res[d_name] = round(float(np.mean(ds)), 4)

    # 3. Counterfactual D_pivot & post-pivot NLL
    def eval_pivot_mode(rm_mat=False, rm_fast=False, rm_slow=False):
        ds, pnlls = [], []
        for _, prefA, prefB, marker, cA, cB, _ in PIVOT_PAIRS:
            pA_len = len(encode_compact(tok, w2i, prefA, 200))
            pB_len = len(encode_compact(tok, w2i, prefB, 200))
            rA = (pA_len if rm_mat else None, pA_len if rm_fast else None, pA_len if rm_slow else None)
            rB = (pB_len if rm_mat else None, pB_len if rm_fast else None, pB_len if rm_slow else None)
            sAA, nAA = score_cont(model, tok, w2i, device, prefA + marker, cA, *rA)
            sAB, _ = score_cont(model, tok, w2i, device, prefA + marker, cB, *rA)
            sBA, _ = score_cont(model, tok, w2i, device, prefB + marker, cA, *rB)
            sBB, nBB = score_cont(model, tok, w2i, device, prefB + marker, cB, *rB)
            ds.append((sAA - sAB) + (sBB - sBA))
            pnlls.append(0.5 * (nAA + nBB))
        return round(float(np.mean(ds)), 4), round(float(np.mean(pnlls)), 4)

    d_piv, post_nll = eval_pivot_mode(False, False, False)

    triple = {}
    if do_triple:
        # Washout reset on CF d64 (reset 16 tokens before continuation so Block 1 window flushes)
        filler64 = " " + " ".join(FILLER[:8])
        def eval_cf64_reset(rm_mat=False, rm_fast=False, rm_slow=False):
            ds = []
            for _, hA, hB, cA, cB, _ in PAIRS:
                pA = len(encode_compact(tok, w2i, hA + filler64, 200))
                pB = len(encode_compact(tok, w2i, hB + filler64, 200))
                wA = max(1, pA - 16)
                wB = max(1, pB - 16)
                rA = (wA if rm_mat else None, wA if rm_fast else None, wA if rm_slow else None)
                rB = (wB if rm_mat else None, wB if rm_fast else None, wB if rm_slow else None)
                sAA, _ = score_cont(model, tok, w2i, device, hA + filler64, cA, *rA)
                sAB, _ = score_cont(model, tok, w2i, device, hA + filler64, cB, *rA)
                sBA, _ = score_cont(model, tok, w2i, device, hB + filler64, cA, *rB)
                sBB, _ = score_cont(model, tok, w2i, device, hB + filler64, cB, *rB)
                ds.append((sAA - sAB) + (sBB - sBA))
            return round(float(np.mean(ds)), 4)

        with torch.no_grad():
            for name, (rm, rf, rs) in [
                ("reset_mat", (True, False, False)),
                ("reset_slow", (False, False, True)),
                ("reset_fast", (False, True, False)),
                ("reset_mat_slow", (True, False, True)),
                ("reset_mat_fast", (True, True, False)),
                ("reset_slow_fast", (False, True, True)),
                ("reset_all", (True, True, True)),
            ]:
                cf64_r = eval_cf64_reset(rm, rf, rs)
                dp_r, pn_r = eval_pivot_mode(rm, rf, rs)
                triple[name] = {
                    "cf_d64": cf64_r,
                    "d_cf64": round(cf64_r - cf_res["d64"], 4),
                    "D_pivot": dp_r,
                    "d_D_pivot": round(dp_r - d_piv, 4),
                    "post_nll": pn_r,
                    "d_post_nll": round(pn_r - post_nll, 4),
                }

    return {
        "bpt": round(bpt, 4),
        "bpc": round(bpc, 4),
        "cf": cf_res,
        "D_pivot": d_piv,
        "post_nll": post_nll,
        "triple": triple,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(EX124C / "tokenizer.json"))
    w_npz = np.load(str(EX124C / "weights_bpe.npz"))
    emb_weight = w_npz["embedding"].astype(np.float32)
    terms = list(w_npz["terms"])
    w2i = {str(w): i for i, w in enumerate(terms)}
    V = len(terms)
    print(f"ex128c: loaded compiled emb_weight {emb_weight.shape}, V={V}, device={device}")

    data = json.loads((AGI2_DIR / "samples" / "data00.json").read_text(encoding="utf-8"))
    stories = [d["story"].strip() for d in data if len(d["story"].strip()) > 100]
    train_stories = stories[:10000]
    val_stories = stories[10000:10200]

    SEQ_LEN = 128
    train_seqs = [encode_compact(tok, w2i, s, max_len=SEQ_LEN) for s in train_stories]
    train_seqs = [s for s in train_seqs if len(s) >= 32]

    # Exact scored-char count for val_seqs
    val_seqs = []
    for s in val_stories:
        enc = tok.encode(s)
        toks = enc.tokens[:SEQ_LEN]
        ids = [w2i.get(w, 0) for w in toks]
        if len(ids) >= 32:
            # exact character length of scored targets (tokens 1..end)
            n_chars = sum(len(w.replace("Ġ", " ")) for w in toks[1:])
            val_seqs.append((ids, max(n_chars, 1)))

    tc = time.time()
    id_codes = compile_identity_codes(train_seqs, vocab_size=V, dk=16, sweeps=4, seed=42)
    print(f"Compiled 16-D identity codebook in {time.time() - tc:.1f}s")

    arms = [
        "A_H_hybrid",
        "B_mat_indep",
        "C_mat_tied",
        "D_mat_H_indep",
        "E_mat_H_tied",
        "F_mat_G_tied",
        "G_H_wide512",
    ]
    EPOCHS = 5
    BATCH_SIZE = 64
    LR = 2e-3
    all_res = {}

    for arm in arms:
        ta = time.time()
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)

        model = CombinedLM(emb_weight, id_codes, arm=arm, d_model=192, n_heads=6, ffn_dim=512, window=16, max_len=256).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total_steps = EPOCHS * (len(train_seqs) // BATCH_SIZE)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

        model.train()
        for ep in range(EPOCHS):
            random.shuffle(train_seqs)
            for i in range(0, len(train_seqs) - BATCH_SIZE + 1, BATCH_SIZE):
                batch = train_seqs[i : i + BATCH_SIZE]
                max_l = max(len(s) for s in batch)
                x_pad = torch.zeros((BATCH_SIZE, max_l - 1), dtype=torch.long, device=device)
                y_pad = torch.full((BATCH_SIZE, max_l - 1), -100, dtype=torch.long, device=device)
                for b_idx, seq in enumerate(batch):
                    L = len(seq) - 1
                    x_pad[b_idx, :L] = torch.tensor(seq[:-1], dtype=torch.long)
                    y_pad[b_idx, :L] = torch.tensor(seq[1:], dtype=torch.long)
                logits = model(x_pad)
                loss = F.cross_entropy(logits.view(-1, V), y_pad.view(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

        do_triple = arm in ("D_mat_H_indep", "E_mat_H_tied", "F_mat_G_tied")
        res = evaluate_arm(model, tok, w2i, V, val_seqs, device, do_triple=do_triple)
        res["params"] = n_params
        res["train_s"] = round(time.time() - ta, 1)
        all_res[arm] = res
        print(
            f"[{arm:<14}] ({n_params/1e6:.2f}M, {res['train_s']:5.1f}s) "
            f"BPT={res['bpt']:.4f} BPC={res['bpc']:.4f} | "
            f"CF d0={res['cf']['d0']:+.3f} d32={res['cf']['d32']:+.3f} d64={res['cf']['d64']:+.3f} | "
            f"D_piv={res['D_pivot']:+.3f} postNLL={res['post_nll']:.3f}",
            flush=True,
        )
        if do_triple:
            for rname, rv in res["triple"].items():
                print(
                    f"    {rname:<16} dCF64={rv['d_cf64']:+.3f}  dD_piv={rv['d_D_pivot']:+.3f}  dPostNLL={rv['d_post_nll']:+.3f}",
                    flush=True,
                )

    out = {"arms": all_res, "elapsed_s": round(time.time() - t0, 1)}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {ROOT / 'results.json'} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
