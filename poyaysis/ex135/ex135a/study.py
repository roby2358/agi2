"""ex135a: Zero-gradient compilation of the residual regularities farmed in ex135.

Uses ONLY closed-form linear algebra (ridge cross-covariance + covariance-aware
SVD truncation) over the cached out-of-compilation residuals r_t = y_t - p_base_t
from ex135/cache_seed135.npz — ZERO gradient descent!

Arms:
  A_compiled      : 4.7037 baseline
  B_bias          : constant intercept only (global miscalibration)
  C_local         : l_t = e_{t-1} -> vocab
  D_uniform       : u_t = mean(e_{t-32:t}) -> frozen dual decoder [D_lag1, E]
  E_uniform_free  : u_t -> vocab
  F_predictive    : q_t = RMSNorm(E^T p_base) -> vocab
  G_joint         : [u_t; q_t; l_t] -> vocab
  H_joint_precond : [u_t; q_t; l_t] with global-mean preconditioned residual
  J_token_newton  : [u_t; q_t; l_t] with per-token diagonal Newton residual
  I_shuffle       : [u_t; q_t; l_t] with independently shuffled residuals (null)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/work/agi2")
EX135_DIR = ROOT / "poyaysis" / "ex135"
OUT_DIR = EX135_DIR / "ex135a"

sys.path.insert(0, str(EX135_DIR))
import study as ex135_study  # noqa: E402

BASE_BITS = 4.703723087341535
C_OUT_GAIN = BASE_BITS - 4.4384  # 0.2653
F_UNIF_GAIN = BASE_BITS - 4.4695  # 0.2342

LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
RANKS = [4, 8, 16, 32, 64, None]
ALPHAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def build_features(split: dict, e_norm: np.ndarray):
    """Compute u_t (uniform 32-tok mean), q_t (pred_emb), l_t (latest tok emb)."""
    pref = split["prefixes"]  # (N, 32)
    valid = (pref != 0).astype(np.float32)  # (N, 32)
    counts = np.maximum(valid.sum(axis=1, keepdims=True), 1.0)
    # Chunked to keep peak RAM low
    n = len(pref)
    d = e_norm.shape[1]
    u = np.empty((n, d), dtype=np.float32)
    l = e_norm[pref[:, -1]].astype(np.float32)
    for s in range(0, n, 8192):
        e = min(n, s + 8192)
        embs = e_norm[pref[s:e]]  # (B, 32, d)
        u[s:e] = (embs * valid[s:e, :, None]).sum(axis=1) / counts[s:e]
    q = split["pred_embs"].astype(np.float32)
    return u, q, l


def standardize_with_intercept(x_tr: np.ndarray, x_dv: np.ndarray, x_ev: np.ndarray):
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    def _tf(x):
        z = (x - mu) / sd
        return np.concatenate([z, np.ones((len(z), 1), dtype=np.float32)], axis=1)
    return _tf(x_tr), _tf(x_dv), _tf(x_ev)


@torch.no_grad()
def compute_cross_cov(
    x_tr: torch.Tensor,
    targets: torch.Tensor,
    log_probs: torch.Tensor,
    mode: str = "raw",
    p_bar: torch.Tensor | None = None,
    eps: float = 1e-2,
    shuffle_perm: torch.Tensor | None = None,
    chunk: int = 4096,
):
    """Single-pass closed-form G = E[r_t x_t^T] (V x D) and C = E[x_t x_t^T] (D x D)."""
    n, d = x_tr.shape
    v = log_probs.shape[1]
    device = x_tr.device
    G = torch.zeros((v, d), dtype=torch.float64, device=device)
    C = (x_tr.double().T @ x_tr.double()) / float(n)
    sat_count = 0
    tot_entries = 0

    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx = shuffle_perm[s:e] if shuffle_perm is not None else slice(s, e)
        xb = x_tr[s:e].double()  # (B, D)
        lp = log_probs[idx].float()
        lp[:, 0] = -1e9
        p = F.softmax(lp, dim=-1)  # (B, V)
        y = F.one_hot(targets[idx], num_classes=v).float()
        r = y - p  # (B, V)
        if mode == "precond":
            r = r / (p_bar.unsqueeze(0) + eps)
            sat_count += int((r.abs() >= 100.0).sum().item())
            tot_entries += r.numel()
            r = torch.clamp(r, -100.0, 100.0)
        elif mode == "newton":
            denom = p * (1.0 - p) + 0.05
            r = torch.clamp(r / denom, -100.0, 100.0)
        G += r.double().T @ xb
    G /= float(n)
    G[0] = 0.0
    sat_rate = (sat_count / max(tot_entries, 1)) if mode == "precond" else 0.0
    return G, C, sat_rate


@torch.no_grad()
def eval_linear_W(
    W: torch.Tensor,
    alpha: float,
    x: torch.Tensor,
    split: dict,
    word_init_mask: np.ndarray,
    device: torch.device,
    full_metrics: bool = False,
    chunk: int = 2048,
):
    """Evaluate softmax(log_p + alpha * (x @ W^T)) on a split."""
    n = len(split["targets"])
    lp_all = torch.from_numpy(split["log_probs"])
    tgt_all = torch.from_numpy(split["targets"]).long()
    pref_all = torch.from_numpy(split["prefixes"]).long()
    Wt = W.float().T  # (D, V)

    nll = np.empty(n, dtype=np.float64)
    top1 = np.empty(n, dtype=np.float64) if full_metrics else None
    top32 = np.empty(n, dtype=np.float64) if full_metrics else None
    cond_abs = np.empty(n, dtype=np.float64) if full_metrics else None

    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        lp = lp_all[s:e].to(device).float()
        tgt = tgt_all[s:e].to(device)
        delta = (x[s:e].float() @ Wt) * alpha
        logits = lp + delta
        logits[:, 0] = -1e9
        log_p = F.log_softmax(logits, dim=-1)
        tgt_lp = log_p.gather(1, tgt.unsqueeze(1)).squeeze(1)
        nll[s:e] = (-tgt_lp / math.log(2.0)).cpu().numpy()

        if full_metrics:
            pred_top32 = torch.topk(logits, 32, dim=-1).indices
            top1[s:e] = (pred_top32[:, 0] == tgt).float().cpu().numpy()
            top32[s:e] = (pred_top32 == tgt.unsqueeze(1)).any(dim=-1).float().cpu().numpy()
            pref = pref_all[s:e].to(device)
            ml = logits.clone()
            ml.scatter_(1, pref, -1e9)
            ml[:, 0] = -1e9
            lp_abs = F.log_softmax(ml, dim=-1)
            cond_abs[s:e] = (-lp_abs.gather(1, tgt.unsqueeze(1)).squeeze(1) / math.log(2.0)).cpu().numpy()

    if not full_metrics:
        return float(nll.mean())

    is_rep = split["is_rep"].astype(bool)
    is_new = ~is_rep
    is_wi = word_init_mask[split["targets"]]
    is_cont = ~is_wi
    bits = float(nll.mean())
    return {
        "bits": bits,
        "delta_bits": bits - BASE_BITS,
        "rec_C_pct": round(100.0 * (BASE_BITS - bits) / C_OUT_GAIN, 2),
        "rec_F_pct": round(100.0 * (BASE_BITS - bits) / F_UNIF_GAIN, 2),
        "top1": float(top1.mean() * 100.0),
        "top32": float(top32.mean() * 100.0),
        "rep_bits": float(nll[is_rep].mean()),
        "new_bits": float(nll[is_new].mean()),
        "cond_absent_bits": float(cond_abs[is_new].mean()),
        "word_init_bits": float(nll[is_wi].mean()),
        "cont_bits": float(nll[is_cont].mean()),
    }


@torch.no_grad()
def fit_and_select_arm(
    name: str,
    x_tr: torch.Tensor,
    x_dv: torch.Tensor,
    x_ev: torch.Tensor,
    G: torch.Tensor,
    C: torch.Tensor,
    dv_split: dict,
    ev_split: dict,
    word_init_mask: np.ndarray,
    device: torch.device,
    decoder_D: torch.Tensor | None = None,
):
    """Select (lambda, rank, alpha) purely on dev, then evaluate once on held-out eval."""
    d = C.shape[0]
    eye_d = torch.eye(d, dtype=torch.float64, device=device)

    # Precompute frozen decoder projection if specified: P_D = D (D^T D + eta I)^-1 D^T
    if decoder_D is not None:
        Dd = decoder_D.double()
        eta = 1e-3
        proj_mat = Dd @ torch.linalg.solve(Dd.T @ Dd + eta * torch.eye(Dd.shape[1], dtype=torch.float64, device=device), Dd.T)
        G_eff = proj_mat @ G
    else:
        G_eff = G

    best_dev = float("inf")
    best_cfg = None
    best_W = None
    rank_curve_best_lam = {}

    for lam in LAMBDAS:
        R = C + lam * eye_d
        # Covariance-aware whitening: R^{-1/2}
        evals, evecs = torch.linalg.eigh(R)
        evals = torch.clamp(evals, min=1e-12)
        R_inv_sqrt = (evecs * (1.0 / torch.sqrt(evals)).unsqueeze(0)) @ evecs.T
        M = G_eff @ R_inv_sqrt  # (V, D)
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)

        for rk in RANKS:
            if rk is None or rk >= len(S):
                W_cand = M @ R_inv_sqrt
                rk_label = "full"
            else:
                W_cand = ((U[:, :rk] * S[:rk].unsqueeze(0)) @ Vh[:rk, :]) @ R_inv_sqrt
                rk_label = str(rk)
            W_cand[0] = 0.0

            # Coarse-to-fine alpha search on dev
            best_a_bits = float("inf")
            best_a = 1.0
            for a in ALPHAS:
                b = eval_linear_W(W_cand, a, x_dv, dv_split, word_init_mask, device, full_metrics=False)
                if b < best_a_bits:
                    best_a_bits = b
                    best_a = a
            # Fine refinement around best_a
            for mult in (0.65, 0.8, 1.25, 1.5):
                a = best_a * mult
                b = eval_linear_W(W_cand, a, x_dv, dv_split, word_init_mask, device, full_metrics=False)
                if b < best_a_bits:
                    best_a_bits = b
                    best_a = a

            if best_a_bits < best_dev:
                best_dev = best_a_bits
                best_cfg = {"lambda": lam, "rank": rk_label, "alpha": round(best_a, 4), "dev_bits": round(best_a_bits, 4)}
                best_W = W_cand.clone()

    ev_res = eval_linear_W(best_W, best_cfg["alpha"], x_ev, ev_split, word_init_mask, device, full_metrics=True)

    # Also record rank curve at the selected lambda on held-out eval
    lam_star = best_cfg["lambda"]
    R = C + lam_star * eye_d
    evals, evecs = torch.linalg.eigh(R)
    evals = torch.clamp(evals, min=1e-12)
    R_inv_sqrt = (evecs * (1.0 / torch.sqrt(evals)).unsqueeze(0)) @ evecs.T
    M = G_eff @ R_inv_sqrt
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    for rk in RANKS:
        if rk is None or rk >= len(S):
            Wk = M @ R_inv_sqrt
            rk_label = "full"
        else:
            Wk = ((U[:, :rk] * S[:rk].unsqueeze(0)) @ Vh[:rk, :]) @ R_inv_sqrt
            rk_label = str(rk)
        Wk[0] = 0.0
        # Pick alpha on dev for this rank
        ba, bb = 1.0, float("inf")
        for a in ALPHAS:
            b = eval_linear_W(Wk, a, x_dv, dv_split, word_init_mask, device, full_metrics=False)
            if b < bb:
                bb, ba = b, a
        eb = eval_linear_W(Wk, ba, x_ev, ev_split, word_init_mask, device, full_metrics=False)
        rank_curve_best_lam[rk_label] = {
            "bits": round(eb, 4),
            "rec_C_pct": round(100.0 * (BASE_BITS - eb) / C_OUT_GAIN, 2),
        }

    return {"cfg": best_cfg, "eval": ev_res, "rank_curve": rank_curve_best_lam}, best_W


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ex135a starting on device={device} (ZERO gradient descent)")

    bank = np.load(EX135_DIR / "bank.npz", allow_pickle=False)
    terms = bank["terms"]
    word_init_mask = np.array([str(t).startswith("▁") for t in terms], dtype=bool)
    word_init_mask[0] = False
    e_norm_np, d_lag1_np, d_out_np = ex135_study.build_frozen_decoders(bank)

    z = np.load(EX135_DIR / "cache_seed135.npz", allow_pickle=False)
    tr = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
    dv = {k[3:]: z[k] for k in z.files if k.startswith("dv_")}
    ev = {k[3:]: z[k] for k in z.files if k.startswith("ev_")}

    u_tr, q_tr, l_tr = build_features(tr, e_norm_np)
    u_dv, q_dv, l_dv = build_features(dv, e_norm_np)
    u_ev, q_ev, l_ev = build_features(ev, e_norm_np)

    tgt_tr_t = torch.from_numpy(tr["targets"]).long().to(device)
    lp_tr_t = torch.from_numpy(tr["log_probs"]).to(device)

    # Compute training-only mean predicted probability p_bar_v for H_joint_precond
    p_bar = torch.zeros(lp_tr_t.shape[1], dtype=torch.float64, device=device)
    for s in range(0, len(lp_tr_t), 4096):
        lp = lp_tr_t[s : s + 4096].float()
        lp[:, 0] = -1e9
        p_bar += F.softmax(lp, dim=-1).double().sum(dim=0)
    p_bar = (p_bar / float(len(lp_tr_t))).float()

    dual_D = torch.from_numpy(np.concatenate([d_lag1_np, d_out_np], axis=1)).to(device)

    # Helper to run an arm
    results = {}

    # A_compiled
    zero_x = torch.ones((len(ev["targets"]), 1), device=device)
    zero_W = torch.zeros((len(terms), 1), device=device)
    results["A_compiled"] = {
        "cfg": {},
        "eval": eval_linear_W(zero_W, 0.0, zero_x, ev, word_init_mask, device, full_metrics=True),
    }
    print(f"[A_compiled     ] bits={results['A_compiled']['eval']['bits']:.4f} | top1={results['A_compiled']['eval']['top1']:.2f}% | rep={results['A_compiled']['eval']['rep_bits']:.3f} new={results['A_compiled']['eval']['new_bits']:.3f}")

    arm_specs = [
        ("B_bias", np.ones((len(u_tr), 1), np.float32), np.ones((len(u_dv), 1), np.float32), np.ones((len(u_ev), 1), np.float32), None, "raw", False),
        ("C_local", l_tr, l_dv, l_ev, None, "raw", False),
        ("D_uniform", u_tr, u_dv, u_ev, dual_D, "raw", False),
        ("E_uniform_free", u_tr, u_dv, u_ev, None, "raw", False),
        ("F_predictive", q_tr, q_dv, q_ev, None, "raw", False),
        ("G_joint", np.concatenate([u_tr, q_tr, l_tr], axis=1), np.concatenate([u_dv, q_dv, l_dv], axis=1), np.concatenate([u_ev, q_ev, l_ev], axis=1), None, "raw", False),
        ("J_token_newton", np.concatenate([u_tr, q_tr, l_tr], axis=1), np.concatenate([u_dv, q_dv, l_dv], axis=1), np.concatenate([u_ev, q_ev, l_ev], axis=1), None, "newton", False),
        ("I_shuffle", np.concatenate([u_tr, q_tr, l_tr], axis=1), np.concatenate([u_dv, q_dv, l_dv], axis=1), np.concatenate([u_ev, q_ev, l_ev], axis=1), None, "raw", True),
    ]

    gen = torch.Generator(device=device)
    gen.manual_seed(135)
    shuf_perm = torch.randperm(len(u_tr), generator=gen, device=device)

    for name, fx_tr, fx_dv, fx_ev, dec_D, mode, is_shuf in arm_specs:
        if name == "B_bias":
            xtr_t = torch.from_numpy(fx_tr).to(device)
            xdv_t = torch.from_numpy(fx_dv).to(device)
            xev_t = torch.from_numpy(fx_ev).to(device)
        else:
            s_tr, s_dv, s_ev = standardize_with_intercept(fx_tr, fx_dv, fx_ev)
            xtr_t = torch.from_numpy(s_tr).to(device)
            xdv_t = torch.from_numpy(s_dv).to(device)
            xev_t = torch.from_numpy(s_ev).to(device)

        G, C, _ = compute_cross_cov(
            xtr_t, tgt_tr_t, lp_tr_t,
            mode=mode,
            shuffle_perm=(shuf_perm if is_shuf else None),
        )
        res, _ = fit_and_select_arm(name, xtr_t, xdv_t, xev_t, G, C, dv, ev, word_init_mask, device, decoder_D=dec_D)
        results[name] = res
        e = res["eval"]
        c = res["cfg"]
        print(
            f"[{name:15s}] bits={e['bits']:.4f} (d={e['delta_bits']:+.4f} | recC={e['rec_C_pct']:5.1f}% recF={e['rec_F_pct']:5.1f}%) | "
            f"top1={e['top1']:.2f}% | rep={e['rep_bits']:.3f} new={e['new_bits']:.3f} abs={e['cond_absent_bits']:.3f} | "
            f"lam={c['lambda']} rk={c['rank']} a={c['alpha']}"
        )

    # H_joint_precond: dev-select eps in {0.001, 0.01, 0.05}
    s_tr, s_dv, s_ev = standardize_with_intercept(
        np.concatenate([u_tr, q_tr, l_tr], axis=1),
        np.concatenate([u_dv, q_dv, l_dv], axis=1),
        np.concatenate([u_ev, q_ev, l_ev], axis=1),
    )
    xtr_t = torch.from_numpy(s_tr).to(device)
    xdv_t = torch.from_numpy(s_dv).to(device)
    xev_t = torch.from_numpy(s_ev).to(device)
    best_h = None
    for eps in (0.001, 0.01, 0.05):
        G, C, sat = compute_cross_cov(xtr_t, tgt_tr_t, lp_tr_t, mode="precond", p_bar=p_bar, eps=eps)
        res, _ = fit_and_select_arm("H_joint_precond", xtr_t, xdv_t, xev_t, G, C, dv, ev, word_init_mask, device)
        res["cfg"]["eps"] = eps
        res["cfg"]["sat_rate"] = round(sat, 6)
        if best_h is None or res["cfg"]["dev_bits"] < best_h["cfg"]["dev_bits"]:
            best_h = res
    results["H_joint_precond"] = best_h
    e = best_h["eval"]
    c = best_h["cfg"]
    print(
        f"[H_joint_precond] bits={e['bits']:.4f} (d={e['delta_bits']:+.4f} | recC={e['rec_C_pct']:5.1f}% recF={e['rec_F_pct']:5.1f}%) | "
        f"top1={e['top1']:.2f}% | rep={e['rep_bits']:.3f} new={e['new_bits']:.3f} abs={e['cond_absent_bits']:.3f} | "
        f"eps={c['eps']} sat={c['sat_rate']:.5f} lam={c['lambda']} rk={c['rank']} a={c['alpha']}"
    )

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print(f"\nDone in {time.time() - t0:.1f}s! Saved {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
