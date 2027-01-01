#!/usr/bin/env python3
"""ex126e: Competition-Compiled Identity Addressing in Projected-Delta-16.

Tests whether separating Contextual Routing from a zero-gradient,
competition-compiled Identity Address codebook (minimizing sum C_ij (c_i^T c_j)^2)
unlocks Storage, Retrieval, and Projection on the 2L W=16 Projected-Delta-16 backbone.

Five matched arms (10K LittleStories, 6 epochs, d=192, W=16, 16x16 Projected-Delta):
  A      : Learned contextual keys (ex126d baseline)
  B      : Learned contextual keys + isotropy/whitening regularizer
  C      : Learned contextual routing + fixed random unit identity codes
  D      : Learned contextual routing + competition-compiled identity codes
  D_shuf : Learned contextual routing + frequency-matched permutation of D's codes
"""

import importlib.util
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
EX126D = EX126 / "ex126d"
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
from coherence_model import RMSNorm, precompute_rope
from study import PAIRS, make_filler, encode_ids as encode_one


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_ex126c = _load_mod("ex126c_mod", EX126C / "study.py")
_ex126d = _load_mod("ex126d_mod", EX126D / "study.py")
LocalTransformerBlock = _ex126c.LocalTransformerBlock
FOUR_WORLD_FIXTURES = _ex126d.FOUR_WORLD_FIXTURES
find_subtoken_idx = _ex126d.find_subtoken_idx

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
MAX_LEN = 256
WINDOW = 16
DK = 16
DV = 16


# ---------------------------------------------------------------------------
# Zero-Gradient Competition-Weighted Interference Compiler
# ---------------------------------------------------------------------------
def build_competition_matrix(seqs: List[List[int]], vocab_size: int, skip_top_freq: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """Story-level competition matrix C_ij = sum_s 1[i,j in U_s] / (|U_s| - 1)."""
    freq = np.zeros(vocab_size, dtype=np.int64)
    for s in seqs:
        for wid in s:
            if wid > 0:
                freq[wid] += 1
    # Identify top-K function-word IDs to exclude from competition graph
    top_ids = set(np.argsort(-freq)[:skip_top_freq].tolist())
    top_ids.add(0)

    C = np.zeros((vocab_size, vocab_size), dtype=np.float32)
    for s in seqs:
        u = [w for w in set(s) if w not in top_ids]
        m = len(u)
        if m < 2:
            continue
        w = 1.0 / (m - 1)
        idx = np.array(u, dtype=np.int64)
        C[np.ix_(idx, idx)] += w
    np.fill_diagonal(C, 0.0)
    return C, freq


def eval_competition_interference(C: np.ndarray, codes: np.ndarray) -> float:
    """Competition-weighted mean squared overlap: sum C_ij (c_i^T c_j)^2 / sum C_ij."""
    denom = float(C.sum())
    if denom <= 0:
        return 0.0
    gram_sq = (codes @ codes.T) ** 2
    return float((C * gram_sq).sum() / denom)


def compile_identity_codes(
    C: np.ndarray,
    dim: int = 16,
    n_sweeps: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (random_codes, compiled_codes, shuffled_compiled_codes) of shape (V, dim)."""
    V = C.shape[0]
    rng = np.random.default_rng(seed)
    rand_codes = rng.standard_normal((V, dim)).astype(np.float32)
    rand_codes /= np.linalg.norm(rand_codes, axis=-1, keepdims=True).clip(1e-8)

    comp_codes = rand_codes.copy()
    deg = C.sum(axis=1)
    order = np.argsort(-deg)
    active = [int(i) for i in order if deg[i] > 0]

    for _sweep in range(n_sweeps):
        for i in active:
            # G_i = sum_j C_ij c_j c_j^T  (16x16)
            w = C[i]  # (V,)
            nz = np.nonzero(w)[0]
            sub_c = comp_codes[nz]  # (K, 16)
            G = (sub_c.T * w[nz]) @ sub_c  # (16, 16)
            evals, evecs = np.linalg.eigh(G)
            # Pick eigenvector in min eigenspace closest to initial random code
            min_ev = evals[0]
            tol = max(1e-6, abs(min_ev) * 1e-4)
            basis = evecs[:, evals <= min_ev + tol]
            if basis.shape[1] == 1:
                c_new = basis[:, 0]
            else:
                proj = basis @ (basis.T @ rand_codes[i])
                nrm = np.linalg.norm(proj)
                c_new = proj / nrm if nrm > 1e-8 else basis[:, 0]
            comp_codes[i] = c_new.astype(np.float32)

    # Frequency-matched permutation (D-shuf): permute within degree-sorted buckets of size 32
    shuf_codes = comp_codes.copy()
    rng_shuf = np.random.default_rng(seed + 999)
    bucket = 32
    for start in range(0, len(active), bucket):
        grp = active[start : start + bucket]
        perm = rng_shuf.permutation(grp)
        shuf_codes[grp] = comp_codes[perm]

    return rand_codes, comp_codes, shuf_codes


# ---------------------------------------------------------------------------
# Projected-Delta-16 Transformer with Learned Keys OR Routed Identity Codes
# ---------------------------------------------------------------------------
class ProjDelta16RoutingTransformer(nn.Module):
    def __init__(
        self,
        emb_weight: np.ndarray,
        arm: str,
        id_codes: Optional[np.ndarray] = None,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_dim: int = 768,
        n_layers: int = 2,
        window: int = 16,
        max_len: int = 256,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.arm = arm
        self.use_codes = id_codes is not None
        self.max_len = max_len
        self.window = window
        vocab_size, emb_dim = emb_weight.shape

        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.emb.weight.data.copy_(torch.as_tensor(emb_weight, dtype=torch.float32))
        self.emb.weight.requires_grad_(False)

        if self.use_codes:
            self.register_buffer("id_codes", torch.as_tensor(id_codes, dtype=torch.float32))
            # Lightweight local contextual routing (d_route = 32)
            self.d_route = 32
            self.rq_write = nn.Linear(d_model, self.d_route, bias=False)
            self.rk_write = nn.Linear(d_model, self.d_route, bias=False)
            self.rq_read = nn.Linear(d_model, self.d_route, bias=False)
            self.rk_read = nn.Linear(d_model, self.d_route, bias=False)
        else:
            self.k_proj = nn.Linear(d_model, DK, bias=False)
            self.q_proj = nn.Linear(d_model, DK, bias=False)

        self.in_proj = nn.Linear(emb_dim, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [LocalTransformerBlock(d_model, n_heads, ffn_dim, window=window, dropout=dropout) for _ in range(n_layers)]
        )

        self.state_ln = RMSNorm(d_model)
        self.v_proj = nn.Linear(d_model, DV, bias=False)
        self.beta_proj = nn.Linear(d_model, 1)
        nn.init.constant_(self.beta_proj.bias, -2.0)
        self.state_out = nn.Linear(DV, d_model)

        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)

        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        idx = torch.arange(max_len)
        diff = idx[:, None] - idx[None, :]
        self.register_buffer("local_mask", (diff >= 0) & (diff < window), persistent=False)

    def _route_codes(self, xn: torch.Tensor, ids: torch.Tensor, rq: nn.Linear, rk: nn.Linear) -> torch.Tensor:
        B, T, _ = xn.shape
        q = rq(xn)  # (B, T, dr)
        k = rk(xn)  # (B, T, dr)
        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(self.d_route)  # (B, T, T)
        mask = self.local_mask[:T, :T]  # True = allowed
        scores = scores.masked_fill(~mask.unsqueeze(0), -1e9)
        alpha = F.softmax(scores, dim=-1)  # (B, T, T)
        c = self.id_codes[ids]  # (B, T, 16)
        routed = torch.bmm(alpha, c)  # (B, T, 16)
        return F.normalize(routed, dim=-1, eps=1e-6)

    def forward(
        self,
        ids: torch.Tensor,
        patch_at: Optional[Tuple[int, torch.Tensor]] = None,
        reset_at: Optional[int] = None,
        return_aux: bool = False,
    ):
        h = self.drop(self.in_proj(self.emb(ids)))
        h = self.blocks[0](h, self.rope_cos, self.rope_sin, self.local_mask)

        xn = self.state_ln(h).float()
        B, T, _ = xn.shape
        if self.use_codes:
            k = self._route_codes(xn, ids, self.rq_write, self.rk_write)
            q = self._route_codes(xn, ids, self.rq_read, self.rk_read)
        else:
            k = F.normalize(self.k_proj(xn), dim=-1, eps=1e-6)
            q = F.normalize(self.q_proj(xn), dim=-1, eps=1e-6)
        v = F.normalize(self.v_proj(xn), dim=-1, eps=1e-6)
        beta = torch.sigmoid(self.beta_proj(xn))

        M = torch.zeros(B, DV, DK, device=h.device, dtype=torch.float32)
        outs = []
        for t in range(T):
            kt = k[:, t, :]
            vt = v[:, t, :]
            bt = beta[:, t, :]
            Mk = torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)
            proj_coeff = (vt * Mk).sum(dim=-1, keepdim=True)
            err = vt - proj_coeff * vt
            M = M + (bt * err).unsqueeze(-1) * kt.unsqueeze(1)
            if reset_at is not None and t == reset_at:
                M = torch.zeros_like(M)
            if patch_at is not None and t == patch_at[0]:
                M = M.clone()
                M[0] = patch_at[1].float()
            rt = torch.bmm(M, q[:, t, :].unsqueeze(-1)).squeeze(-1)
            outs.append(rt)

        r = torch.stack(outs, dim=1).to(h.dtype)
        r_proj = self.state_out(r)
        h = h + self.drop(r_proj)
        for blk in self.blocks[1:]:
            h = blk(h, self.rope_cos, self.rope_sin, self.local_mask)
        logits = self.head(self.ln_f(h))

        if return_aux:
            aux = {
                "state_last": M.detach(),
                "k": k.detach(),
                "q": q.detach(),
                "beta": beta.detach(),
                "readout_rms": float(r_proj.float().pow(2).mean().sqrt().item()),
            }
            return logits, aux
        return logits, k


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
                logits, _ = net(x)
                logits = logits.float()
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
        logits, _ = net(x, patch_at=patch_at, reset_at=reset_at)
    logits = logits[0]
    logits[:, 0] = -1e9
    lp = F.log_softmax(logits, dim=-1)
    return sum(float(lp[pos - 1, all_ids[pos]].item()) for pos in range(start, len(all_ids)) if all_ids[pos] != 0)


def lofo_ridge_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, lam: float = 1.0) -> float:
    """Leave-one-family-out linear probe accuracy on 16-D readout vectors."""
    hits, total = 0, 0
    for g in np.unique(groups):
        tr = groups != g
        te = groups == g
        Xtr, ytr = X[tr], y[tr] * 2.0 - 1.0  # {-1, +1}
        Xte, yte = X[te], y[te]
        # Add bias
        Xtr_b = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        Xte_b = np.hstack([Xte, np.ones((len(Xte), 1))])
        w = np.linalg.solve(Xtr_b.T @ Xtr_b + lam * np.eye(Xtr_b.shape[1]), Xtr_b.T @ ytr)
        preds = (Xte_b @ w > 0).astype(np.int64)
        hits += int((preds == yte).sum())
        total += len(yte)
    return hits / max(1, total)


def run_arm(
    arm: str,
    id_codes: Optional[np.ndarray],
    whiten_lam: float,
    emb_weight,
    vocab,
    word_to_id,
    tok,
    tr_pack,
    dv_pack,
    dv_chars,
    device,
) -> Dict:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    tr_inp, tr_tgt, tr_mask = tr_pack
    dv_inp, dv_tgt, dv_mask = dv_pack

    net = ProjDelta16RoutingTransformer(emb_weight, arm=arm, id_codes=id_codes).to(device)
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"\n================ ARM: {arm} ({n_params:,} params) ================", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.01)
    epochs = 6
    batch_size = 64
    total_steps = epochs * ((len(tr_inp) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    eye16 = torch.eye(DK, device=device) / DK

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
                logits, k_used = net(x)
                logits[:, :, 0] = -1e4
                loss = F.cross_entropy(logits[m], y[m])
                if whiten_lam > 0.0:
                    kf = k_used[m].float()
                    cov = (kf.T @ kf) / max(1, kf.shape[0])
                    loss = loss + whiten_lam * ((cov - eye16) ** 2).sum()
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

    # Standard CF at d=0 and d=64 + state-reset ablation
    cf = {}
    for d in (0, 64):
        filler = make_filler(tok, d)
        Ds, Ds_reset = [], []
        for _fam, hA, hB, cA, cB, _neut in PAIRS:
            pA = encode_one(tok, word_to_id, hA + filler)
            pB = encode_one(tok, word_to_id, hB + filler)
            icA = encode_one(tok, word_to_id, cA)
            icB = encode_one(tok, word_to_id, cB)
            D = (score_cont(net, pA, icA, device) - score_cont(net, pA, icB, device)) - (
                score_cont(net, pB, icA, device) - score_cont(net, pB, icB, device)
            )
            Ds.append(D)
            if d == 64:
                Dr = (score_cont(net, pA, icA, device, reset_at=len(pA) - 1) - score_cont(net, pA, icB, device, reset_at=len(pA) - 1)) - (
                    score_cont(net, pB, icA, device, reset_at=len(pB) - 1) - score_cont(net, pB, icB, device, reset_at=len(pB) - 1)
                )
                Ds_reset.append(Dr)
        cf[f"d{d}_mean_D"] = round(float(np.mean(Ds)), 4)
        if d == 64:
            cf["d64_reset_mean_D"] = round(float(np.mean(Ds_reset)), 4)
    print(f"  CF: d0={cf['d0_mean_D']:+.4f}  d64={cf['d64_mean_D']:+.4f}  d64_reset={cf['d64_reset_mean_D']:+.4f}", flush=True)

    # 3-Stage Evaluation on Four-World Fixture at d=64
    filler64 = make_filler(tok, 64)
    probe_X_A, probe_y_A, probe_g_A = [], [], []
    probe_X_B, probe_y_B, probe_g_B = [], [], []
    ret_same, ret_cross = [], []
    key_cos_cross = []
    nat_dA_list, nat_dB_list = [], []
    sel_dA_list, sel_dB_list, wrong_dA_list = [], [], []

    for f_idx, fx in enumerate(FOUR_WORLD_FIXTURES):
        w_aux = {}
        w_p = {}
        for wkey in ("W00", "W10", "W01", "W11"):
            pids = encode_one(tok, word_to_id, fx[wkey] + filler64)
            w_p[wkey] = pids
            with torch.no_grad():
                _, aux = net(torch.tensor([pids], device=device), return_aux=True)
            w_aux[wkey] = aux

        cA_open = encode_one(tok, word_to_id, fx["cA_open"])
        cA_res = encode_one(tok, word_to_id, fx["cA_res"])
        cB_open = encode_one(tok, word_to_id, fx["cB_open"])
        cB_res = encode_one(tok, word_to_id, fx["cB_res"])

        toks00 = [vocab[i] for i in w_p["W00"]]
        idx_entA = find_subtoken_idx(toks00, fx["entA"])
        idx_entB = find_subtoken_idx(toks00, fx["entB"])
        kA = w_aux["W00"]["k"][0, idx_entA]
        kB = w_aux["W00"]["k"][0, idx_entB]
        key_cos_cross.append(float((kA * kB).sum().item()))

        # Stage 1 (Storage): readout M_t k_A and M_t k_B across all 4 worlds
        for wkey, yA, yB in [("W00", 0, 0), ("W10", 1, 0), ("W01", 0, 1), ("W11", 1, 1)]:
            M = w_aux[wkey]["state_last"][0]
            probe_X_A.append(torch.mv(M, kA).cpu().numpy())
            probe_y_A.append(yA)
            probe_g_A.append(f_idx)
            probe_X_B.append(torch.mv(M, kB).cpu().numpy())
            probe_y_B.append(yB)
            probe_g_B.append(f_idx)

        # Stage 2 (Retrieval): query emitted at entity A mention in continuation cA_open
        full_cA = w_p["W00"] + cA_open
        with torch.no_grad():
            _, aux_cA = net(torch.tensor([full_cA[:-1]], device=device), return_aux=True)
        q_cA = aux_cA["q"][0, len(w_p["W00"])]  # query at first continuation token (entity A)
        ret_same.append(float((q_cA * kA).sum().item()))
        ret_cross.append(float((q_cA * kB).sum().item()))

        # Stage 3 (Projection): Natural W10-W00 and Rank-1 mention_key transplant
        mA_00 = score_cont(net, w_p["W00"], cA_res, device) - score_cont(net, w_p["W00"], cA_open, device)
        mB_00 = score_cont(net, w_p["W00"], cB_res, device) - score_cont(net, w_p["W00"], cB_open, device)
        mA_10 = score_cont(net, w_p["W10"], cA_res, device) - score_cont(net, w_p["W10"], cA_open, device)
        mB_10 = score_cont(net, w_p["W10"], cB_res, device) - score_cont(net, w_p["W10"], cB_open, device)
        nat_dA_list.append(mA_10 - mA_00)
        nat_dB_list.append(abs(mB_10 - mB_00))

        M00 = w_aux["W00"]["state_last"][0]
        M11 = w_aux["W11"]["state_last"][0]
        t_patch = len(w_p["W00"]) - 1

        M_sel = M00 + torch.outer(torch.mv(M11 - M00, kA), kA)
        mA_sel = score_cont(net, w_p["W00"], cA_res, device, patch_at=(t_patch, M_sel)) - score_cont(net, w_p["W00"], cA_open, device, patch_at=(t_patch, M_sel))
        mB_sel = score_cont(net, w_p["W00"], cB_res, device, patch_at=(t_patch, M_sel)) - score_cont(net, w_p["W00"], cB_open, device, patch_at=(t_patch, M_sel))
        sel_dA_list.append(mA_sel - mA_00)
        sel_dB_list.append(abs(mB_sel - mB_00))

        M_wrong = M00 + torch.outer(torch.mv(M11 - M00, kB), kB)
        mA_wrong = score_cont(net, w_p["W00"], cA_res, device, patch_at=(t_patch, M_wrong)) - score_cont(net, w_p["W00"], cA_open, device, patch_at=(t_patch, M_wrong))
        wrong_dA_list.append(mA_wrong - mA_00)

    storage_acc_A = lofo_ridge_probe(np.array(probe_X_A), np.array(probe_y_A), np.array(probe_g_A))
    storage_acc_B = lofo_ridge_probe(np.array(probe_X_B), np.array(probe_y_B), np.array(probe_g_B))

    res = {
        "arm": arm,
        "trainable_params": n_params,
        "dev_bpc": round(dev_bpc, 4),
        "cf": cf,
        "stage1_storage": {
            "probe_acc_A": round(storage_acc_A, 4),
            "probe_acc_B": round(storage_acc_B, 4),
            "key_cos_cross": round(float(np.mean(key_cos_cross)), 4),
        },
        "stage2_retrieval": {
            "q_dot_kA": round(float(np.mean(ret_same)), 4),
            "q_dot_kB": round(float(np.mean(ret_cross)), 4),
            "selectivity_gap": round(float(np.mean(ret_same) - np.mean(ret_cross)), 4),
        },
        "stage3_projection": {
            "nat_W10_dA": round(float(np.mean(nat_dA_list)), 4),
            "nat_W10_abs_dB": round(float(np.mean(nat_dB_list)), 4),
            "sel_kA_dA": round(float(np.mean(sel_dA_list)), 4),
            "sel_kA_abs_dB": round(float(np.mean(sel_dB_list)), 4),
            "wrong_kB_dA": round(float(np.mean(wrong_dA_list)), 4),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"  Stage 1 (Storage):   probeA={storage_acc_A:.3f}  probeB={storage_acc_B:.3f}  cos(kA,kB)={res['stage1_storage']['key_cos_cross']:+.3f}", flush=True)
    print(f"  Stage 2 (Retrieval): q.kA={res['stage2_retrieval']['q_dot_kA']:+.3f}  q.kB={res['stage2_retrieval']['q_dot_kB']:+.3f}  gap={res['stage2_retrieval']['selectivity_gap']:+.3f}", flush=True)
    print(f"  Stage 3 (Proj d64):  nat_dA={res['stage3_projection']['nat_W10_dA']:+.4f}  sel_kA_dA={res['stage3_projection']['sel_kA_dA']:+.4f}  |collat|={res['stage3_projection']['sel_kA_abs_dB']:.4f}  wrong_kB_dA={res['stage3_projection']['wrong_kB_dA']:+.4f}", flush=True)
    return res


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOK_PATH))
    with np.load(WEIGHTS_PATH) as bank:
        emb_weight = bank["embedding"].copy()
        vocab = bank["terms"].tolist()
    word_to_id = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    stories = list(islice(raw_stories(), 10500))
    tr_texts, dv_texts = stories[:10000], stories[10000:10500]
    tr_seqs = [[word_to_id.get(w, 0) for w in tok.encode(t).tokens[:MAX_LEN]] for t in tr_texts]
    tr_seqs = [s for s in tr_seqs if len(s) >= 8]
    dv_seqs = [[word_to_id.get(w, 0) for w in tok.encode(t).tokens[:MAX_LEN]] for t in dv_texts]
    dv_seqs = [s for s in dv_seqs if len(s) >= 8]
    dv_chars = sum(len(t) for t in dv_texts)

    # Zero-gradient interference compiler on train stories + pre-training check on dev stories
    print("=== ZERO-GRADIENT INTERFERENCE COMPILER ===", flush=True)
    C_tr, _ = build_competition_matrix(tr_seqs, V, skip_top_freq=60)
    C_dv, _ = build_competition_matrix(dv_seqs, V, skip_top_freq=60)
    rand_codes, comp_codes, shuf_codes = compile_identity_codes(C_tr, dim=DK, n_sweeps=4, seed=42)

    pre_geom = {
        "train_interference": {
            "C_random": round(eval_competition_interference(C_tr, rand_codes), 5),
            "D_compiled": round(eval_competition_interference(C_tr, comp_codes), 5),
            "D_shuf": round(eval_competition_interference(C_tr, shuf_codes), 5),
        },
        "dev_heldout_interference": {
            "C_random": round(eval_competition_interference(C_dv, rand_codes), 5),
            "D_compiled": round(eval_competition_interference(C_dv, comp_codes), 5),
            "D_shuf": round(eval_competition_interference(C_dv, shuf_codes), 5),
        },
    }
    print(f"  Train interference  (lower=better): {pre_geom['train_interference']}", flush=True)
    print(f"  Dev   interference  (lower=better): {pre_geom['dev_heldout_interference']}", flush=True)

    tr_pack = pack_sequences(tr_seqs)
    dv_pack = pack_sequences(dv_seqs)

    arms_cfg = [
        ("A_learned", None, 0.0),
        ("B_whiten", None, 0.5),
        ("C_random_codes", rand_codes, 0.0),
        ("D_compiled_codes", comp_codes, 0.0),
        ("D_shuf_codes", shuf_codes, 0.0),
    ]
    all_res = {}
    for arm_name, codes, wlam in arms_cfg:
        all_res[arm_name] = run_arm(arm_name, codes, wlam, emb_weight, vocab, word_to_id, tok, tr_pack, dv_pack, dv_chars, device)

    out = {"pre_training_geometry": pre_geom, "arms": all_res, "total_elapsed_s": round(time.time() - t0, 2)}
    out_path = ROOT / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {out['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
