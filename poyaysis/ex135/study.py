"""ex135: Compiled SOTA Teddy on TinyStories + trainable Input & Output heads.

Freezes the zero-gradient compiled SOTA Teddy backbone (recompiled on 2,000
TinyStories) and adds two minimal, farmable 32-dim causal attention heads:
  - Input head (interpretation): queries with latest token e_{t-1}, decodes via
    frozen lag-1 transition operator D_lag1.
  - Output head (expression): queries with compiled predictive expectation
    RMSNorm(E^T p_base), decodes via frozen embedding matrix E.

Trains 6 arms (A_compiled, B_input, C_output, D_both, E_output_static,
F_both_uniform), runs 5 farming diagnostics (including rank-k truncation for
compilation potential), and generates paired LittleStories continuations.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import multiprocessing as mp
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/work/agi2")
TEDDY_DIR = Path("/work/teddy")
EX_DIR = ROOT / "poyaysis" / "ex135"
DATA_PATH = ROOT / "samples" / "data00.json"

sys.path.insert(0, str(TEDDY_DIR))
import compiler as teddy_compiler  # noqa: E402
import model as teddy_model  # noqa: E402

SEED = 135
CTX_LEN = 32
HEAD_DIM = 32
N_LAG_BUCKETS = 8
TRAIN_BUDGET = 65536
DEV_BUDGET = 8192
EVAL_STORIES = 100
TRAIN_STORIES = 500
DEV_STORIES = 50
COMPILE_STORIES = 2000

# 8 relative-lag buckets over 32-token causal window (d=0 is most recent t-1)
LAG_BUCKET_MAP = np.zeros(CTX_LEN, dtype=np.int64)
for _d in range(CTX_LEN):
    if _d < 4:
        LAG_BUCKET_MAP[_d] = _d
    elif _d < 8:
        LAG_BUCKET_MAP[_d] = 4
    elif _d < 16:
        LAG_BUCKET_MAP[_d] = 5
    elif _d < 24:
        LAG_BUCKET_MAP[_d] = 6
    else:
        LAG_BUCKET_MAP[_d] = 7
BUCKET_NAMES = ["d=0", "d=1", "d=2", "d=3", "d=4..7", "d=8..15", "d=16..23", "d=24..31"]
BUCKET_WIDTHS = np.array([1, 1, 1, 1, 4, 8, 8, 8], dtype=np.float64)


def load_splits():
    raw = json.loads(DATA_PATH.read_text(encoding="utf8"))
    seen = set()
    stories = []
    for item in raw:
        s = item["story"].strip() if isinstance(item, dict) else str(item).strip()
        if s and s not in seen:
            seen.add(s)
            stories.append(s)
    rng = random.Random(SEED)
    rng.shuffle(stories)
    n0 = COMPILE_STORIES
    n1 = n0 + TRAIN_STORIES
    n2 = n1 + DEV_STORIES
    n3 = n2 + EVAL_STORIES
    return stories[:n0], stories[n0:n1], stories[n1:n2], stories[n2:n3]


def rms_norm_rows(mat: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(mat * mat, axis=1, keepdims=True) + 1e-12)
    out = mat / rms
    out[0] = 0.0
    return out


def build_frozen_decoders(bank):
    """Build centered, unit-RMS-scaled D_lag1 and D_out, plus RMSNorm(E)."""
    e_raw = bank["embedding"].astype(np.float64)
    e_norm = rms_norm_rows(e_raw)

    # Lag-1 operator: lags[0] = (E W_Q1) (E W_K1)^T / sqrt(r)
    # So for u_t in R^d, delta_logits = (E W_K1) (W_Q1^T u_t) / sqrt(r) = D_lag1 @ u_t
    wq1 = bank["lag"][0, 0].astype(np.float64)  # (d, r)
    wk1 = bank["lag"][0, 1].astype(np.float64)  # (d, r)
    r = wq1.shape[1]
    d_lag1 = ((e_raw @ wk1) @ wq1.T) / math.sqrt(r)  # (V, d)

    def _center_scale(D):
        D = D.copy()
        D[1:] -= D[1:].mean(axis=0, keepdims=True)
        D[0] = 0.0
        ms_norm = float(np.mean(np.sum(D[1:] * D[1:], axis=1)))
        D /= math.sqrt(max(ms_norm, 1e-12))
        return D.astype(np.float32)

    return e_norm.astype(np.float32), _center_scale(d_lag1), _center_scale(e_raw)


# Global worker state for multiprocessing prediction caching
_G_MODEL = None
_G_E_NORM = None


def _init_worker(bank_path: str):
    global _G_MODEL, _G_E_NORM
    bank = np.load(bank_path, allow_pickle=False)
    _G_MODEL = teddy_model.Model(bank)
    _G_E_NORM = rms_norm_rows(bank["embedding"].astype(np.float64))


def _process_story(ids: np.ndarray):
    m = _G_MODEL
    e_norm = _G_E_NORM
    prefixes = []
    targets = []
    log_probs = []
    pred_embs = []
    is_rep = []
    n = len(ids)
    for i in range(1, n):
        tgt = int(ids[i])
        if tgt == 0:
            continue
        pref_full = ids[max(0, i - teddy_model.WINDOW) : i]
        p = m.predict(pref_full)
        p = np.clip(p, 1e-12, 1.0)
        lp = np.log(p)
        pe = p @ e_norm
        pe = pe / math.sqrt(float(np.mean(pe * pe)) + 1e-12)

        win = np.zeros(CTX_LEN, dtype=np.int32)
        tail = pref_full[-CTX_LEN:]
        win[CTX_LEN - len(tail) :] = tail

        prefixes.append(win)
        targets.append(tgt)
        log_probs.append(lp.astype(np.float16))
        pred_embs.append(pe.astype(np.float16))
        is_rep.append(int(tgt in pref_full))
    if not targets:
        return None
    return (
        np.stack(prefixes),
        np.array(targets, dtype=np.int32),
        np.stack(log_probs),
        np.stack(pred_embs),
        np.array(is_rep, dtype=np.uint8),
    )


def cache_split(bank_path: Path, model_obj, stories: list[str], budget: int | None, n_workers: int = 8):
    encoded = [model_obj.encode(s) for s in stories]
    # Trim stories if budget is set so we don't compute way more than needed
    if budget is not None:
        kept = []
        est = 0
        for row in encoded:
            kept.append(row)
            est += max(0, len(row) - 1)
            if est >= int(budget * 1.05):
                break
        encoded = kept

    ctx = mp.get_context("spawn")
    parts = []
    with ctx.Pool(processes=n_workers, initializer=_init_worker, initargs=(str(bank_path),)) as pool:
        for idx, p in enumerate(pool.imap_unordered(_process_story, encoded, chunksize=4), 1):
            if p is not None:
                parts.append(p)
            if idx % 50 == 0 or idx == len(encoded):
                print(f"  cached {idx}/{len(encoded)} stories...", flush=True)

    prefixes = np.concatenate([p[0] for p in parts], axis=0)
    targets = np.concatenate([p[1] for p in parts], axis=0)
    log_probs = np.concatenate([p[2] for p in parts], axis=0)
    pred_embs = np.concatenate([p[3] for p in parts], axis=0)
    is_rep = np.concatenate([p[4] for p in parts], axis=0)

    if budget is not None and len(targets) > budget:
        prefixes = prefixes[:budget]
        targets = targets[:budget]
        log_probs = log_probs[:budget]
        pred_embs = pred_embs[:budget]
        is_rep = is_rep[:budget]

    return {
        "prefixes": prefixes,
        "targets": targets,
        "log_probs": log_probs,
        "pred_embs": pred_embs,
        "is_rep": is_rep,
    }


class ResidualAttentionHead(nn.Module):
    """Single 32-dim causal attention head with 8 relative-lag biases and frozen decoder."""

    def __init__(self, d_model: int, d_head: int, decoder: torch.Tensor, uniform: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head
        self.uniform = uniform
        self.register_buffer("decoder", decoder)  # (V, d_model)
        # Lag bucket index for each of the 32 positions: pos 31 is d=0, pos 0 is d=31
        pos_to_bucket = torch.tensor(LAG_BUCKET_MAP[::-1].copy(), dtype=torch.long)
        self.register_buffer("pos_to_bucket", pos_to_bucket)

        if not uniform:
            self.wq = nn.Linear(d_model, d_head, bias=False)
            self.wk = nn.Linear(d_model, d_head, bias=False)
            self.lag_bias = nn.Parameter(torch.zeros(N_LAG_BUCKETS))
            nn.init.xavier_uniform_(self.wq.weight)
            nn.init.xavier_uniform_(self.wk.weight)
        else:
            self.wq = None
            self.wk = None
            self.lag_bias = None

        self.wv = nn.Linear(d_model, d_head, bias=False)
        self.wo = nn.Linear(d_head, d_model, bias=False)
        nn.init.xavier_uniform_(self.wv.weight)
        nn.init.zeros_(self.wo.weight)  # Zero-init for exact baseline equivalence
        self.attn_drop = nn.Dropout(0.05)

    def forward(
        self,
        q_vec: torch.Tensor,
        kv_embs: torch.Tensor,
        valid_mask: torch.Tensor,
        use_lag_bias: bool = True,
        return_attn: bool = False,
    ):
        # q_vec: (B, d), kv_embs: (B, L, d), valid_mask: (B, L) bool
        if self.uniform:
            w = valid_mask.float()
            attn = w / w.sum(dim=-1, keepdim=True).clamp(min=1.0)
        else:
            q = self.wq(q_vec)  # (B, H)
            k = self.wk(kv_embs)  # (B, L, H)
            scores = torch.einsum("bh,blh->bl", q, k) / math.sqrt(self.d_head)
            if use_lag_bias:
                scores = scores + self.lag_bias[self.pos_to_bucket]
            scores = scores.masked_fill(~valid_mask, -1e9)
            attn = F.softmax(scores, dim=-1)
            attn = self.attn_drop(attn)

        v = self.wv(kv_embs)  # (B, L, H)
        ctx = torch.einsum("bl,blh->bh", attn, v)  # (B, H)
        u = self.wo(ctx)  # (B, d)
        delta_logits = F.linear(u, self.decoder)  # (B, V)
        if return_attn:
            return delta_logits, attn
        return delta_logits


class HybridTeddy(nn.Module):
    def __init__(
        self,
        e_norm: torch.Tensor,
        d_lag1: torch.Tensor,
        d_out: torch.Tensor,
        use_input: bool,
        use_output: bool,
        output_static: bool = False,
        uniform: bool = False,
    ):
        super().__init__()
        self.register_buffer("e_norm", e_norm)  # (V, d)
        self.use_input = use_input
        self.use_output = use_output
        self.output_static = output_static
        d_model = e_norm.shape[1]
        self.input_head = (
            ResidualAttentionHead(d_model, HEAD_DIM, d_lag1, uniform=uniform) if use_input else None
        )
        self.output_head = (
            ResidualAttentionHead(d_model, HEAD_DIM, d_out, uniform=uniform) if use_output else None
        )

    def forward(
        self,
        prefixes: torch.Tensor,
        log_probs: torch.Tensor,
        pred_embs: torch.Tensor,
        enable_input: bool = True,
        enable_output: bool = True,
        use_lag_bias: bool = True,
    ):
        valid = prefixes != 0  # (B, L)
        kv_embs = self.e_norm[prefixes]  # (B, L, d)
        latest_emb = kv_embs[:, -1, :]  # (B, d)
        logits = log_probs.float()

        if self.input_head is not None and enable_input:
            logits = logits + self.input_head(
                latest_emb, kv_embs, valid, use_lag_bias=use_lag_bias
            )
        if self.output_head is not None and enable_output:
            q_out = latest_emb if self.output_static else pred_embs.float()
            logits = logits + self.output_head(
                q_out, kv_embs, valid, use_lag_bias=use_lag_bias
            )
        return logits


@torch.no_grad()
def evaluate_model(
    net: HybridTeddy,
    data: dict,
    word_init_mask: np.ndarray,
    device: torch.device,
    enable_input: bool = True,
    enable_output: bool = True,
    use_lag_bias: bool = True,
    batch_size: int = 1024,
):
    net.eval()
    n = len(data["targets"])
    nll = np.empty(n, dtype=np.float64)
    top1 = np.empty(n, dtype=np.float64)
    top32 = np.empty(n, dtype=np.float64)
    cond_absent = np.empty(n, dtype=np.float64)

    prefixes_t = torch.from_numpy(data["prefixes"]).long()
    targets_t = torch.from_numpy(data["targets"]).long()
    lp_t = torch.from_numpy(data["log_probs"])
    pe_t = torch.from_numpy(data["pred_embs"])

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        pref = prefixes_t[start:end].to(device)
        tgt = targets_t[start:end].to(device)
        lp = lp_t[start:end].to(device)
        pe = pe_t[start:end].to(device)

        logits = net(
            pref, lp, pe,
            enable_input=enable_input,
            enable_output=enable_output,
            use_lag_bias=use_lag_bias,
        )
        logits[:, 0] = -1e9
        log_p = F.log_softmax(logits, dim=-1)
        tgt_lp = log_p.gather(1, tgt.unsqueeze(1)).squeeze(1)
        nll[start:end] = (-tgt_lp / math.log(2.0)).cpu().numpy()

        pred_top32 = torch.topk(logits, 32, dim=-1).indices
        top1[start:end] = (pred_top32[:, 0] == tgt).float().cpu().numpy()
        top32[start:end] = (pred_top32 == tgt.unsqueeze(1)).any(dim=-1).float().cpu().numpy()

        # Conditional absent NLL: mask out tokens in prefix_32
        masked_logits = logits.clone()
        masked_logits.scatter_(1, pref, -1e9)
        masked_logits[:, 0] = -1e9
        log_p_abs = F.log_softmax(masked_logits, dim=-1)
        tgt_lp_abs = log_p_abs.gather(1, tgt.unsqueeze(1)).squeeze(1)
        cond_absent[start:end] = (-tgt_lp_abs / math.log(2.0)).cpu().numpy()

    is_rep = data["is_rep"].astype(bool)
    is_new = ~is_rep
    is_wi = word_init_mask[data["targets"]]
    is_cont = ~is_wi

    return {
        "bits": float(nll.mean()),
        "top1": float(top1.mean() * 100.0),
        "top32": float(top32.mean() * 100.0),
        "rep_bits": float(nll[is_rep].mean()) if is_rep.any() else 0.0,
        "new_bits": float(nll[is_new].mean()) if is_new.any() else 0.0,
        "cond_absent_bits": float(cond_absent[is_new].mean()) if is_new.any() else 0.0,
        "word_init_bits": float(nll[is_wi].mean()) if is_wi.any() else 0.0,
        "cont_bits": float(nll[is_cont].mean()) if is_cont.any() else 0.0,
    }


def train_arm(
    name: str,
    net: HybridTeddy,
    train_data: dict,
    dev_data: dict,
    word_init_mask: np.ndarray,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 1e-3,
    wd: float = 1e-2,
    patience: int = 3,
):
    net = net.to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    if not params:
        return net, {"epochs_run": 0, "best_dev_bits": evaluate_model(net, dev_data, word_init_mask, device)["bits"]}

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    n_train = len(train_data["targets"])
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = 100

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / max(1.0, float(total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    pref_all = torch.from_numpy(train_data["prefixes"]).long().to(device)
    tgt_all = torch.from_numpy(train_data["targets"]).long().to(device)
    lp_all = torch.from_numpy(train_data["log_probs"]).to(device)
    pe_all = torch.from_numpy(train_data["pred_embs"]).to(device)

    best_dev = float("inf")
    best_state = None
    bad_epochs = 0
    gen = torch.Generator(device=device)
    gen.manual_seed(SEED)

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = net(pref_all[idx], lp_all[idx], pe_all[idx])
                logits[:, 0] = -1e9
            loss = F.cross_entropy(logits.float(), tgt_all[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

        dev_res = evaluate_model(net, dev_data, word_init_mask, device)
        dev_bits = dev_res["bits"]
        if dev_bits < best_dev - 1e-4:
            best_dev = dev_bits
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return net, {"epochs_run": ep, "best_dev_bits": best_dev}


@torch.no_grad()
def farm_heads(
    net_both: HybridTeddy,
    eval_data: dict,
    terms: np.ndarray,
    word_init_mask: np.ndarray,
    base_eval: dict,
    both_eval: dict,
    device: torch.device,
):
    net_both.eval()
    farm = {}

    # 1. Causal contribution (zero each head independently in D_both)
    in_only = evaluate_model(net_both, eval_data, word_init_mask, device, enable_input=True, enable_output=False)
    out_only = evaluate_model(net_both, eval_data, word_init_mask, device, enable_input=False, enable_output=True)
    farm["causal_contribution"] = {
        "base": base_eval,
        "both": both_eval,
        "input_active_only": in_only,
        "output_active_only": out_only,
        "delta_bits_both": both_eval["bits"] - base_eval["bits"],
        "delta_bits_input_only": in_only["bits"] - base_eval["bits"],
        "delta_bits_output_only": out_only["bits"] - base_eval["bits"],
        "delta_bits_drop_input": out_only["bits"] - both_eval["bits"],
        "delta_bits_drop_output": in_only["bits"] - both_eval["bits"],
    }

    # 2. Lag geometry
    lag_diag = {}
    pref_t = torch.from_numpy(eval_data["prefixes"]).long().to(device)
    pe_t = torch.from_numpy(eval_data["pred_embs"]).to(device)
    valid_t = pref_t != 0
    kv_t = net_both.e_norm[pref_t]
    latest_t = kv_t[:, -1, :]

    for hname, head, q_src in [
        ("input", net_both.input_head, latest_t),
        ("output", net_both.output_head, pe_t.float()),
    ]:
        # Compute attention weights over eval in chunks
        mass_by_bucket = np.zeros(N_LAG_BUCKETS, dtype=np.float64)
        avail_by_bucket = np.zeros(N_LAG_BUCKETS, dtype=np.float64)
        ent_sum = 0.0
        n_tot = len(pref_t)
        pos_b = LAG_BUCKET_MAP[::-1]
        for s in range(0, n_tot, 1024):
            e = min(n_tot, s + 1024)
            _, attn = head(q_src[s:e], kv_t[s:e], valid_t[s:e], use_lag_bias=True, return_attn=True)
            a_np = attn.cpu().numpy()
            v_np = valid_t[s:e].cpu().numpy()
            ent_sum += float((-a_np * np.log2(np.clip(a_np, 1e-12, 1.0))).sum())
            for b in range(N_LAG_BUCKETS):
                mask_b = pos_b == b
                mass_by_bucket[b] += float(a_np[:, mask_b].sum())
                avail_by_bucket[b] += float(v_np[:, mask_b].sum())
        mass_by_bucket /= n_tot
        per_pos_mass = (mass_by_bucket * n_tot) / np.maximum(avail_by_bucket, 1.0)
        nolag_eval = evaluate_model(
            net_both, eval_data, word_init_mask, device,
            enable_input=(hname == "input"),
            enable_output=(hname == "output"),
            use_lag_bias=False,
        )
        base_single = in_only["bits"] if hname == "input" else out_only["bits"]
        lag_diag[hname] = {
            "learned_biases": {BUCKET_NAMES[i]: round(float(head.lag_bias[i].item()), 4) for i in range(N_LAG_BUCKETS)},
            "raw_attn_mass": {BUCKET_NAMES[i]: round(float(mass_by_bucket[i]), 4) for i in range(N_LAG_BUCKETS)},
            "per_pos_attn_mass": {BUCKET_NAMES[i]: round(float(per_pos_mass[i]), 4) for i in range(N_LAG_BUCKETS)},
            "mean_attn_entropy_bits": round(ent_sum / n_tot, 4),
            "delta_bits_remove_lag_bias": round(nolag_eval["bits"] - base_single, 4),
        }
    farm["lag_geometry"] = lag_diag

    # 3 & 4. Effective QK and OV operators
    e_np = net_both.e_norm.cpu().numpy()  # (V, d)
    # Frequency mask: only inspect tokens that appear reasonably often (first 600 non-unk tokens)
    top_vocab = min(600, len(terms) - 1)
    qk_diag = {}
    ov_diag = {}

    for hname, head in [("input", net_both.input_head), ("output", net_both.output_head)]:
        wq = head.wq.weight.detach().cpu().numpy()  # (H, d)
        wk = head.wk.weight.detach().cpu().numpy()  # (H, d)
        wv = head.wv.weight.detach().cpu().numpy()  # (H, d)
        wo = head.wo.weight.detach().cpu().numpy()  # (d, H)
        dec = head.decoder.detach().cpu().numpy()   # (V, d)

        a_qk = wq.T @ wk  # (d, d), rank <= 32
        sv_qk = np.linalg.svd(a_qk, compute_uv=False)[:16]
        sym_norm = float(np.linalg.norm(0.5 * (a_qk + a_qk.T)))
        skew_norm = float(np.linalg.norm(0.5 * (a_qk - a_qk.T)))

        # Top Q-K token pairs among top_vocab
        q_tok = e_np[1 : top_vocab + 1] @ wq.T
        k_tok = e_np[1 : top_vocab + 1] @ wk.T
        qk_mat = (q_tok @ k_tok.T) / math.sqrt(HEAD_DIM)
        flat_idx = np.argpartition(qk_mat.ravel(), -15)[-15:]
        flat_idx = flat_idx[np.argsort(-qk_mat.ravel()[flat_idx])]
        top_qk_pairs = []
        for fi in flat_idx:
            qi, ki = divmod(int(fi), top_vocab)
            top_qk_pairs.append({
                "query": str(terms[qi + 1]),
                "key": str(terms[ki + 1]),
                "score": round(float(qk_mat[qi, ki]), 3),
            })

        qk_diag[hname] = {
            "top_singular_values": [round(float(x), 4) for x in sv_qk[:10]],
            "sym_fraction": round(sym_norm / max(sym_norm + skew_norm, 1e-12), 4),
            "skew_fraction": round(skew_norm / max(sym_norm + skew_norm, 1e-12), 4),
            "top_qk_pairs": top_qk_pairs,
        }

        b_ov = wo @ wv  # (d, d), rank <= 32
        sv_ov = np.linalg.svd(b_ov, compute_uv=False)[:16]
        # R_ov[src, dst] = dec[dst] @ (wo @ wv @ e_np[src])
        v_src = e_np[1 : top_vocab + 1] @ wv.T  # (T, H)
        u_src = v_src @ wo.T  # (T, d)
        r_ov = u_src @ dec[1 : top_vocab + 1].T  # (T, T)

        top_pos_idx = np.argpartition(r_ov.ravel(), -15)[-15:]
        top_pos_idx = top_pos_idx[np.argsort(-r_ov.ravel()[top_pos_idx])]
        top_neg_idx = np.argpartition(r_ov.ravel(), 15)[:15]
        top_neg_idx = top_neg_idx[np.argsort(r_ov.ravel()[top_neg_idx])]

        ov_diag[hname] = {
            "top_singular_values": [round(float(x), 4) for x in sv_ov[:10]],
            "top_promoted": [
                {
                    "src": str(terms[divmod(int(fi), top_vocab)[0] + 1]),
                    "dst": str(terms[divmod(int(fi), top_vocab)[1] + 1]),
                    "delta_logit": round(float(r_ov.ravel()[fi]), 3),
                }
                for fi in top_pos_idx
            ],
            "top_suppressed": [
                {
                    "src": str(terms[divmod(int(fi), top_vocab)[0] + 1]),
                    "dst": str(terms[divmod(int(fi), top_vocab)[1] + 1]),
                    "delta_logit": round(float(r_ov.ravel()[fi]), 3),
                }
                for fi in top_neg_idx
            ],
        }
    farm["effective_qk"] = qk_diag
    farm["effective_ov"] = ov_diag

    # 5. Compilation potential: rank-k SVD truncation of W_O W_V and W_Q^T W_K
    trunc_diag = {}
    orig_state = {k: v.detach().clone() for k, v in net_both.state_dict().items()}
    total_gain = base_eval["bits"] - both_eval["bits"]

    for r_k in [1, 2, 4, 8, 16]:
        net_both.load_state_dict(orig_state)
        for head in (net_both.input_head, net_both.output_head):
            # Truncate W_O @ W_V to rank r_k
            wv = head.wv.weight.data.float()  # (H, d)
            wo = head.wo.weight.data.float()  # (d, H)
            u, s, vh = torch.linalg.svd(wo @ wv, full_matrices=False)
            s_sqrt = torch.sqrt(s[:r_k])
            new_wo = torch.zeros_like(wo)
            new_wv = torch.zeros_like(wv)
            new_wo[:, :r_k] = u[:, :r_k] * s_sqrt.unsqueeze(0)
            new_wv[:r_k, :] = s_sqrt.unsqueeze(1) * vh[:r_k, :]
            head.wo.weight.data.copy_(new_wo)
            head.wv.weight.data.copy_(new_wv)

            # Truncate W_Q^T @ W_K to rank r_k
            wq = head.wq.weight.data.float()
            wk = head.wk.weight.data.float()
            u2, s2, vh2 = torch.linalg.svd(wq.T @ wk, full_matrices=False)
            s2_sqrt = torch.sqrt(s2[:r_k])
            new_wq = torch.zeros_like(wq)
            new_wk = torch.zeros_like(wk)
            new_wq[:r_k, :] = (u2[:, :r_k] * s2_sqrt.unsqueeze(0)).T
            new_wk[:r_k, :] = s2_sqrt.unsqueeze(1) * vh2[:r_k, :]
            head.wq.weight.data.copy_(new_wq)
            head.wk.weight.data.copy_(new_wk)

        ev = evaluate_model(net_both, eval_data, word_init_mask, device)
        gain = base_eval["bits"] - ev["bits"]
        trunc_diag[f"rank_{r_k}"] = {
            "bits": round(ev["bits"], 4),
            "gain_bits": round(gain, 4),
            "retained_pct": round(100.0 * gain / max(total_gain, 1e-12), 2),
        }
    net_both.load_state_dict(orig_state)
    farm["compilation_potential"] = trunc_diag
    return farm


@torch.no_grad()
def generate_paired_examples(
    m: teddy_model.Model,
    net_both: HybridTeddy,
    e_norm_np: np.ndarray,
    eval_stories: list[str],
    device: torch.device,
    out_path: Path,
):
    net_both.eval()
    lines = []
    prompts = []
    for s in eval_stories[:5]:
        words = s.split()
        prompts.append(" ".join(words[:8]))

    for pi, prompt in enumerate(prompts):
        seed = 1000 + pi
        lines.append(f"=== Prompt {pi + 1} (seed {seed}): {prompt!r} ===")
        for cond_name, use_heads, ccg_w in [
            ("A_compiled (CCG off)", False, 0.0),
            ("A_compiled (CCG on)", False, 1.5),
            ("D_both (CCG off)", True, 0.0),
            ("D_both (CCG on)", True, 1.5),
        ]:
            rng = np.random.default_rng(seed)
            ids = list(m.encode(prompt))
            start = len(ids)
            beam = m.ccg.parse_ids(ids, m.terms) if (m.ccg is not None and ccg_w > 0.0) else None
            for _ in range(96):
                p = m.predict(ids)
                if use_heads:
                    p_clip = np.clip(p, 1e-12, 1.0)
                    lp = np.log(p_clip)
                    pe = p_clip @ e_norm_np
                    pe = pe / math.sqrt(float(np.mean(pe * pe)) + 1e-12)
                    win = np.zeros(CTX_LEN, dtype=np.int64)
                    tail = ids[-CTX_LEN:]
                    win[CTX_LEN - len(tail) :] = tail
                    logits = net_both(
                        torch.from_numpy(win).unsqueeze(0).to(device),
                        torch.from_numpy(lp).float().unsqueeze(0).to(device),
                        torch.from_numpy(pe).float().unsqueeze(0).to(device),
                    )[0].cpu().numpy()
                    logits[0] = -1e9
                    logits -= logits.max()
                    p = np.exp(logits)
                    p /= p.sum()
                if beam is not None and ccg_w > 0.0:
                    bias = m.ccg.logit_bias(beam, weight=ccg_w)
                    p = p * np.exp(bias - bias.max())
                    p /= p.sum()
                p[ids[-8:]] *= 0.5
                top = np.argsort(-p, kind="stable")[:32]
                nxt = int(rng.choice(top, p=p[top] / p[top].sum()))
                ids.append(nxt)
                if beam is not None:
                    beam = m.ccg.step_beam(beam, nxt, str(m.terms[nxt]))
            text = m.decode(ids[start:]).replace("\n", " ")
            lines.append(f"  [{cond_name}]: {text}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf8")


def main():
    t0 = time.time()
    EX_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ex135 starting on device={device}")

    compile_stories, train_stories, dev_stories, eval_stories = load_splits()
    print(f"Splits: compile={len(compile_stories)}, train={len(train_stories)}, dev={len(dev_stories)}, eval={len(eval_stories)}")

    bank_path = EX_DIR / "bank.npz"
    if not bank_path.exists():
        t_c = time.time()
        bank = teddy_compiler.compile_rows(compile_stories, "tinystories_seed135_2000")
        np.savez(bank_path, **bank)
        print(f"Compiled SOTA Teddy on TinyStories in {time.time() - t_c:.1f}s ({len(bank['terms'])-1} BPE + <unk>)")
    else:
        bank = np.load(bank_path, allow_pickle=False)
        print(f"Loaded cached {bank_path} ({len(bank['terms'])-1} BPE + <unk>)")

    m = teddy_model.Model(bank)
    e_norm_np, d_lag1_np, d_out_np = build_frozen_decoders(bank)
    terms = bank["terms"]
    word_init_mask = np.array([str(t).startswith("▁") for t in terms], dtype=bool)
    word_init_mask[0] = False

    cache_path = EX_DIR / "cache_seed135.npz"
    if not cache_path.exists():
        t_p = time.time()
        print("Caching frozen compiled predictions (train/dev/eval) with 8 workers...")
        tr = cache_split(bank_path, m, train_stories, TRAIN_BUDGET, n_workers=8)
        dv = cache_split(bank_path, m, dev_stories, DEV_BUDGET, n_workers=8)
        ev = cache_split(bank_path, m, eval_stories, None, n_workers=8)
        np.savez(
            cache_path,
            **{f"tr_{k}": v for k, v in tr.items()},
            **{f"dv_{k}": v for k, v in dv.items()},
            **{f"ev_{k}": v for k, v in ev.items()},
        )
        print(f"Cached predictions in {time.time() - t_p:.1f}s: train={len(tr['targets'])}, dev={len(dv['targets'])}, eval={len(ev['targets'])}")
    else:
        z = np.load(cache_path, allow_pickle=False)
        tr = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
        dv = {k[3:]: z[k] for k in z.files if k.startswith("dv_")}
        ev = {k[3:]: z[k] for k in z.files if k.startswith("ev_")}
        print(f"Loaded cached predictions: train={len(tr['targets'])}, dev={len(dv['targets'])}, eval={len(ev['targets'])}")

    e_norm_t = torch.from_numpy(e_norm_np)
    d_lag1_t = torch.from_numpy(d_lag1_np)
    d_out_t = torch.from_numpy(d_out_np)

    arms_cfg = [
        ("A_compiled", False, False, False, False),
        ("B_input", True, False, False, False),
        ("C_output", False, True, False, False),
        ("D_both", True, True, False, False),
        ("E_output_static", False, True, True, False),
        ("F_both_uniform", True, True, False, True),
    ]

    results = {}
    trained_nets = {}

    # Zero-init equivalence check
    net_check = HybridTeddy(e_norm_t, d_lag1_t, d_out_t, True, True).to(device)
    base_check = HybridTeddy(e_norm_t, d_lag1_t, d_out_t, False, False).to(device)
    b0 = evaluate_model(base_check, ev, word_init_mask, device)["bits"]
    b1 = evaluate_model(net_check, ev, word_init_mask, device)["bits"]
    assert abs(b0 - b1) < 1e-4, f"Zero-init mismatch: {b0} vs {b1}"
    print(f"Zero-init check PASSED: compiled={b0:.6f}, zero-init D_both={b1:.6f}")

    for name, u_in, u_out, out_stat, unif in arms_cfg:
        t_a = time.time()
        torch.manual_seed(SEED)
        net = HybridTeddy(e_norm_t, d_lag1_t, d_out_t, u_in, u_out, output_static=out_stat, uniform=unif)
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        net, tr_info = train_arm(name, net, tr, dv, word_init_mask, device)
        ev_res = evaluate_model(net, ev, word_init_mask, device)
        results[name] = {
            "params": n_params,
            "train_info": tr_info,
            "eval": ev_res,
            "elapsed_s": round(time.time() - t_a, 2),
        }
        trained_nets[name] = net
        print(
            f"[{name:16s}] params={n_params:6d} | ep={tr_info['epochs_run']:2d} | "
            f"bits={ev_res['bits']:.4f} | top1={ev_res['top1']:.2f}% | top32={ev_res['top32']:.2f}% | "
            f"rep={ev_res['rep_bits']:.3f} new={ev_res['new_bits']:.3f} abs={ev_res['cond_absent_bits']:.3f} "
            f"({results[name]['elapsed_s']}s)"
        )

    print("\nRunning 5 farming diagnostics on D_both...")
    farm = farm_heads(
        trained_nets["D_both"],
        ev,
        terms,
        word_init_mask,
        results["A_compiled"]["eval"],
        results["D_both"]["eval"],
        device,
    )

    print("Generating 5 paired LittleStories continuations...")
    generate_paired_examples(m, trained_nets["D_both"], e_norm_np, eval_stories, device, EX_DIR / "examples.txt")

    (EX_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    (EX_DIR / "farm.json").write_text(json.dumps(farm, indent=2), encoding="utf8")
    print(f"\nDone in {time.time() - t0:.1f}s! Saved results.json, farm.json, examples.txt")

    # Print key farming highlights
    print("\n=== COMPILATION POTENTIAL (Rank-k SVD truncation of D_both) ===")
    for k, v in farm["compilation_potential"].items():
        print(f"  {k:8s}: bits={v['bits']:.4f} | gain={v['gain_bits']:+.4f} | retained={v['retained_pct']:.1f}%")


if __name__ == "__main__":
    main()
