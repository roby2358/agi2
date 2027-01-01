"""ex129: Prelude -> Looped Abstract Core -> Coda on pure-calculated BPE Whitman.

Tests whether a shared, analytically compiled residual transition operator
W_delta(m) = E[z_{t+h} - z_t | proto m] improves forward projection through
iterative readdressing (K=1,2,4, adaptive) compared to frozen-address smoothing,
shuffled transitions, zero-iteration Coda, Prelude-only, and production Whitman.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

WHITMAN_DIR = Path("/work/whitman")
sys.path.insert(0, str(WHITMAN_DIR))

from compiler import MODEL as WHITMAN_WEIGHTS, encode, split
from model import Model, WINDOW, _softmax, combine, routes

CORPUS = Path("/work/agi2/samples/whitman.txt")
OUT_DIR = Path(__file__).resolve().parent


def unit_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    return x / norms


def softmax_rows(x):
    z = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def js_divergence_rows(p, q):
    m = 0.5 * (p + q)
    eps = 1e-12
    kl_pm = np.sum(p * np.log((p + eps) / (m + eps)), axis=1)
    kl_qm = np.sum(q * np.log((q + eps) / (m + eps)), axis=1)
    return 0.5 * (kl_pm + kl_qm)


def prelude_logits(model, prefix):
    """Exact Prelude logits: Layer 0 (prior + lags + forward) + 3-token memory bank (no Layer 1/2)."""
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = model.logp.copy()
    for k, token in enumerate(x[::-1][: len(model.lags)]):
        score += model.lags[k][token] / (k + 1)
    score += model.forward.score(x)
    score += model.deep.memory_score(x)
    return score


def score_from_logits(model, prefix, raw_score):
    """Apply copy_score, prefix routing, and Invention identically to Model.predict."""
    x = np.asarray(prefix[-WINDOW:], dtype=int)
    score = raw_score.copy()
    pre_probs = np.exp(score - score.max())
    pre_probs /= pre_probs.sum()
    score += model.forward.copy_score(x, pre_probs)
    base = np.exp(score - score.max())
    base /= base.sum()
    ptr = model.pointer(x)
    ev = np.zeros(len(score), dtype=np.float64)
    reads = np.array([ptr, *routes(x, 1, len(score)), *routes(x, 2, len(score)), ev])
    routed = combine(base, reads, model.routed)
    return model.invention.apply(prefix, base, routed)


def collect_split_data(model, rows, max_samples=None, seed=129, collect_futures=False):
    """Collect runtime-matched z0, prelude logits, targets, and optional future z_{t+h}."""
    rng = np.random.default_rng(seed)
    indices = list(range(len(rows)))
    if max_samples is not None:
        rng.shuffle(indices)

    z0_list = []
    pre_list = []
    tgt_list = []
    pref_list = []
    poem_ids = []
    fut = {1: [], 4: [], 16: []} if collect_futures else None

    for p_idx in indices:
        row = rows[p_idx]
        if len(row) < 2:
            continue
        # Precompute runtime-matched 64-token z0 at every position in this poem.
        states = None
        if collect_futures:
            states = np.zeros((len(row), 320), dtype=np.float64)
            for t in range(len(row)):
                pref = row[max(0, t - WINDOW + 1) : t + 1]
                s = model.deep.state(pref)
                nrm = float(np.linalg.norm(s))
                states[t] = s / max(nrm, 1e-12)

        step = 1
        if max_samples is not None:
            step = max(1, len(row) // 50)

        for i in range(1, len(row)):
            if row[i] == 0:
                continue
            if max_samples is not None and ((i - 1) % step != 0):
                continue
            prefix = row[max(0, i - WINDOW) : i]
            if states is not None:
                z0 = states[i - 1]
            else:
                s = model.deep.state(prefix)
                z0 = s / max(float(np.linalg.norm(s)), 1e-12)
            z0_list.append(z0)
            pre_list.append(prelude_logits(model, prefix).astype("f"))
            tgt_list.append(int(row[i]))
            pref_list.append(prefix)
            poem_ids.append(p_idx)
            if collect_futures:
                t = i - 1
                for h in (1, 4, 16):
                    if t + h < len(row):
                        fut[h].append(states[t + h] - states[t])
                    else:
                        fut[h].append(np.full(320, np.nan))
            if max_samples is not None and len(tgt_list) >= max_samples:
                break
        if max_samples is not None and len(tgt_list) >= max_samples:
            break

    out = {
        "z0": np.asarray(z0_list, dtype=np.float64),
        "pre_logits": np.asarray(pre_list, dtype=np.float64),
        "targets": np.asarray(tgt_list, dtype=int),
        "prefixes": pref_list,
        "poem_ids": np.asarray(poem_ids, dtype=int),
    }
    if collect_futures:
        out["fut_disp"] = {h: np.asarray(fut[h], dtype=np.float64) for h in (1, 4, 16)}
    return out


def compile_w_delta(z0, fut_disp, proto, beta):
    """Compile W_delta[:, m] = E[z_{t+h} - z_t | proto m] weighted by softmax(beta * P @ z0)."""
    valid = ~np.isnan(fut_disp[:, 0])
    zv = z0[valid]
    dv = fut_disp[valid]
    a0 = softmax_rows(beta * (zv @ proto.T))  # (N, M)
    denom = a0.sum(axis=0, keepdims=True).clip(1e-12)  # (1, M)
    w_delta = (dv.T @ a0) / denom  # (D, M)
    return w_delta


def run_loop(z0, proto, w_delta, alpha, beta, steps, frozen=False, adaptive=False, rel_tol=0.05):
    """Run K steps of damped input-injected abstract looping."""
    z = z0.copy()
    a0 = softmax_rows(beta * (z0 @ proto.T))
    n = len(z0)
    max_k = 8 if adaptive else steps
    iters_used = np.zeros(n, dtype=int)
    active = np.ones(n, dtype=bool)
    delta0 = np.zeros(n, dtype=np.float64)

    diag = {"delta_k": [], "n_eff": [], "r_js": []}
    a_prev = a0

    for k in range(max_k):
        a_k = a0 if frozen else softmax_rows(beta * (z @ proto.T))
        step_vec = z0 + (a_k @ w_delta.T)
        z_next = unit_rows((1.0 - alpha) * z + alpha * step_vec)
        dk = np.linalg.norm(z_next - z, axis=1)

        if k == 0:
            delta0 = np.maximum(dk, 1e-8)

        # Record diagnostics on all examples for fixed-K, or active for adaptive.
        a_next = softmax_rows(beta * (z_next @ proto.T))
        ent = -np.sum(a_next * np.log(a_next.clip(1e-12)), axis=1)
        diag["delta_k"].append(float(dk.mean()))
        diag["n_eff"].append(float(np.exp(ent).mean()))
        diag["r_js"].append(float(js_divergence_rows(a_next, a_prev).mean()))
        a_prev = a_next

        if adaptive:
            z[active] = z_next[active]
            iters_used[active] = k + 1
            if k >= 1:
                converged = (dk / delta0 < rel_tol) | (dk < 1e-6)
                active = active & (~converged)
                if not np.any(active):
                    break
        else:
            z = z_next
            iters_used[:] = k + 1

    a_final = softmax_rows(beta * (z @ proto.T))
    feat = np.concatenate([z, a_final], axis=1)
    if adaptive:
        diag["mean_iters"] = float(iters_used.mean())
        diag["frac_max_k"] = float((iters_used == max_k).mean())
    return z, feat, diag


def fit_coda(feat, pre_logits, targets, reg_scale=1e-1):
    """Closed-form ridge readout fitted to Prelude residuals."""
    p0 = softmax_rows(pre_logits)
    r = -p0
    r[np.arange(len(targets)), targets] += 1.0
    d = feat.shape[1]
    reg = reg_scale * len(feat)
    gram = feat.T @ feat + reg * np.eye(d)
    w = np.linalg.solve(gram, feat.T @ r)
    w[:, 0] = 0.0
    return w


def evaluate_arm(model, split_data, delta_logits=None):
    """Evaluate All, Repeated, New, Cond-Absent bits, Top-1, Top-32."""
    totals = np.zeros((3, 4), dtype=np.float64)
    counts = np.zeros(3, dtype=int)
    per_target_bits = np.zeros(len(split_data["targets"]), dtype=np.float64)

    for idx, (prefix, target, pre_l) in enumerate(
        zip(split_data["prefixes"], split_data["targets"], split_data["pre_logits"])
    ):
        raw = pre_l if delta_logits is None else (pre_l + delta_logits[idx])
        p = score_from_logits(model, prefix, raw)
        repeated = target in prefix
        groups = [0, 1 if repeated else 2]
        counts[groups] += 1
        cond = p[target]
        if not repeated:
            cond /= max(1.0 - p[np.unique(prefix)].sum(), 1e-12)
        b = -np.log2(max(p[target], 1e-15))
        per_target_bits[idx] = b
        totals[groups] += [
            b,
            p.argmax() == target,
            (p > p[target]).sum() < 32,
            -np.log2(max(cond, 1e-15)),
        ]

    res = {}
    for label, c, tot in zip(("all", "repeated", "new"), counts, totals):
        if c:
            loss, t1, t32, cond = tot / c
            res[label] = {
                "count": int(c),
                "bits": float(loss),
                "top1": float(t1),
                "top32": float(t32),
                "cond_bits": float(cond),
            }
    res["per_target_bits"] = per_target_bits
    return res


def displacement_alignment(z_final, z0, fut_disp):
    """Compute mean cosine alignment A_k = cos(z^(K) - z^(0), z_{t+h} - z_t)."""
    step = z_final - z0
    step_norm = np.linalg.norm(step, axis=1)
    out = {}
    for h, dv in fut_disp.items():
        valid = (~np.isnan(dv[:, 0])) & (step_norm > 1e-12)
        dv_norm = np.linalg.norm(dv[valid], axis=1)
        ok = dv_norm > 1e-12
        if not np.any(ok):
            out[f"h{h}"] = 0.0
            continue
        s = step[valid][ok] / step_norm[valid][ok, None]
        d = dv[valid][ok] / dv_norm[ok, None]
        out[f"h{h}"] = float(np.sum(s * d, axis=1).mean())
    return out


def main():
    t0 = time.time()
    print("Loading Whitman checkpoint and corpus...")
    with np.load(WHITMAN_WEIGHTS) as bank:
        model = Model(bank)
        merges = bank["merges"]
        proto = bank["layer2_proto"].astype(np.float64)

    train_all, test_poems = split(CORPUS)
    dev_poems = train_all[: len(test_poems)]
    const_poems = train_all[len(test_poems) :]

    const_rows = encode(const_poems, model.terms, merges)
    dev_rows = encode(dev_poems, model.terms, merges)
    test_rows = encode(test_poems, model.terms, merges)

    # 1. Verify production Whitman baseline on held-out test poems.
    print("Verifying production Whitman baseline on 38 held-out poems...")
    prod_totals = np.zeros((3, 4), dtype=np.float64)
    prod_counts = np.zeros(3, dtype=int)
    for row in test_rows:
        for i in range(1, len(row)):
            if row[i] == 0:
                continue
            prefix = row[max(0, i - WINDOW) : i]
            target = int(row[i])
            p = model.predict(prefix)
            rep = target in prefix
            g = [0, 1 if rep else 2]
            prod_counts[g] += 1
            cond = p[target] / max(1.0 - p[np.unique(prefix)].sum(), 1e-12) if not rep else p[target]
            prod_totals[g] += [
                -np.log2(max(p[target], 1e-15)),
                p.argmax() == target,
                (p > p[target]).sum() < 32,
                -np.log2(max(cond, 1e-15)),
            ]
    prod_all = prod_totals[0] / prod_counts[0]
    prod_new = prod_totals[2] / prod_counts[2]
    print(
        f"P_prod verified: n={prod_counts[0]} All={prod_all[0]:.4f} bits "
        f"Top1={prod_all[1]:.2%} Top32={prod_all[2]:.2%} CondAbsent={prod_new[3]:.4f}"
    )

    # 2. Collect construction, dev, and test runtime-matched states & prelude logits.
    print("Collecting construction (10K), dev (38 poems), and test (38 poems) data...")
    const_data = collect_split_data(model, const_rows, max_samples=10000, seed=129, collect_futures=True)
    dev_data = collect_split_data(model, dev_rows, max_samples=3000, seed=130, collect_futures=True)
    test_data = collect_split_data(model, test_rows, max_samples=None, seed=131, collect_futures=True)
    print(
        f"Collected: const={len(const_data['targets'])}, "
        f"dev={len(dev_data['targets'])}, test={len(test_data['targets'])} ({time.time()-t0:.1f}s)"
    )

    # 3. Dev-set calibration of (alpha, beta) for h=4 using K=2 loop.
    print("\n--- Dev calibration (h=4, K=2) ---")
    best_cfg = None
    best_dev_bits = float("inf")
    dev_grid = []
    for beta in (6.0, 12.0, 24.0):
        w_delta = compile_w_delta(const_data["z0"], const_data["fut_disp"][4], proto, beta)
        for alpha in (0.25, 0.5, 0.75):
            _, f_tr, _ = run_loop(const_data["z0"], proto, w_delta, alpha, beta, steps=2)
            w_coda = fit_coda(f_tr, const_data["pre_logits"], const_data["targets"])
            _, f_dv, d_dv = run_loop(dev_data["z0"], proto, w_delta, alpha, beta, steps=2)
            res_dv = evaluate_arm(model, dev_data, f_dv @ w_coda)
            bits_dv = res_dv["all"]["bits"]
            dev_grid.append(
                {
                    "alpha": alpha,
                    "beta": beta,
                    "dev_bits": bits_dv,
                    "dev_top1": res_dv["all"]["top1"],
                    "delta_0": d_dv["delta_k"][0],
                    "delta_1": d_dv["delta_k"][1],
                    "n_eff_1": d_dv["n_eff"][1],
                }
            )
            print(
                f"  alpha={alpha:.2f} beta={beta:4.1f} -> dev_bits={bits_dv:.4f} "
                f"top1={res_dv['all']['top1']:.2%} d0={d_dv['delta_k'][0]:.4f} "
                f"d1={d_dv['delta_k'][1]:.4f} Neff={d_dv['n_eff'][1]:.1f}"
            )
            if bits_dv < best_dev_bits:
                best_dev_bits = bits_dv
                best_cfg = (alpha, beta)

    alpha_opt, beta_opt = best_cfg
    print(f"Selected on dev: alpha={alpha_opt}, beta={beta_opt} (dev_bits={best_dev_bits:.4f})")

    # 4. Run full 9-arm matrix on held-out test poems for h=4.
    print("\n--- Held-out 38 poems (17,157 targets) · h=4 ---")
    w_delta_h4 = compile_w_delta(const_data["z0"], const_data["fut_disp"][4], proto, beta_opt)
    rng_shuf = np.random.default_rng(777)
    perm = rng_shuf.permutation(w_delta_h4.shape[1])
    w_delta_shuf = w_delta_h4[:, perm]

    # Fit Fixed-K1 Coda once on B_1pass construction features.
    _, f_tr_k1, _ = run_loop(const_data["z0"], proto, w_delta_h4, alpha_opt, beta_opt, steps=1)
    w_coda_fixed_k1 = fit_coda(f_tr_k1, const_data["pre_logits"], const_data["targets"])

    results = {
        "P_prod": {
            "all_bits": float(prod_all[0]),
            "all_top1": float(prod_all[1]),
            "all_top32": float(prod_all[2]),
            "cond_absent_bits": float(prod_new[3]),
        },
        "dev_calibration": {"best_alpha": alpha_opt, "best_beta": beta_opt, "grid": dev_grid},
        "h4_arms": {},
        "h1_arms": {},
    }

    # A_prelude (K=0, no Coda)
    res_pre = evaluate_arm(model, test_data, None)
    results["h4_arms"]["A_prelude"] = {
        "all_bits": res_pre["all"]["bits"],
        "all_top1": res_pre["all"]["top1"],
        "all_top32": res_pre["all"]["top32"],
        "cond_absent_bits": res_pre["new"]["cond_bits"],
    }
    print(
        f"  A_prelude : bits={res_pre['all']['bits']:.4f} top1={res_pre['all']['top1']:.2%} "
        f"cond_abs={res_pre['new']['cond_bits']:.4f}"
    )

    arm_specs = [
        ("A0_coda", 0, False, False, w_delta_h4),
        ("B_1pass", 1, False, False, w_delta_h4),
        ("C_loop2", 2, False, False, w_delta_h4),
        ("D_loop4", 4, False, False, w_delta_h4),
        ("E_frozen4", 4, True, False, w_delta_h4),
        ("F_adaptive", 8, False, True, w_delta_h4),
        ("G_shuffle4", 4, False, False, w_delta_shuf),
    ]

    for name, k_steps, frozen, adaptive, wd in arm_specs:
        if k_steps == 0:
            z_tr = const_data["z0"]
            f_tr = np.concatenate([z_tr, softmax_rows(beta_opt * (z_tr @ proto.T))], axis=1)
            z_te = test_data["z0"]
            f_te = np.concatenate([z_te, softmax_rows(beta_opt * (z_te @ proto.T))], axis=1)
            diag_te = {}
        else:
            z_tr, f_tr, _ = run_loop(
                const_data["z0"], proto, wd, alpha_opt, beta_opt, k_steps, frozen=frozen, adaptive=adaptive
            )
            z_te, f_te, diag_te = run_loop(
                test_data["z0"], proto, wd, alpha_opt, beta_opt, k_steps, frozen=frozen, adaptive=adaptive
            )

        w_refit = fit_coda(f_tr, const_data["pre_logits"], const_data["targets"])
        res_fixed = evaluate_arm(model, test_data, f_te @ w_coda_fixed_k1)
        res_refit = evaluate_arm(model, test_data, f_te @ w_refit)
        align = displacement_alignment(z_te, test_data["z0"], test_data["fut_disp"]) if k_steps > 0 else {}

        results["h4_arms"][name] = {
            "fixed_k1": {
                "all_bits": res_fixed["all"]["bits"],
                "all_top1": res_fixed["all"]["top1"],
                "all_top32": res_fixed["all"]["top32"],
                "cond_absent_bits": res_fixed["new"]["cond_bits"],
            },
            "refitted": {
                "all_bits": res_refit["all"]["bits"],
                "all_top1": res_refit["all"]["top1"],
                "all_top32": res_refit["all"]["top32"],
                "cond_absent_bits": res_refit["new"]["cond_bits"],
            },
            "alignment": align,
            "dynamics": diag_te,
        }
        print(
            f"  {name:10}: FixedK1={res_fixed['all']['bits']:.4f} ({res_fixed['all']['top1']:.2%}) | "
            f"Refit={res_refit['all']['bits']:.4f} ({res_refit['all']['top1']:.2%}) | "
            f"Align={align}"
        )

    # 5. Secondary horizon check: h=1 on (B_1pass, D_loop4, E_frozen4).
    print("\n--- Secondary horizon check · h=1 (B_1pass, D_loop4, E_frozen4) ---")
    w_delta_h1 = compile_w_delta(const_data["z0"], const_data["fut_disp"][1], proto, beta_opt)
    _, f_tr_h1_k1, _ = run_loop(const_data["z0"], proto, w_delta_h1, alpha_opt, beta_opt, steps=1)
    w_coda_h1_k1 = fit_coda(f_tr_h1_k1, const_data["pre_logits"], const_data["targets"])

    for name, k_steps, frozen in (("B_1pass", 1, False), ("D_loop4", 4, False), ("E_frozen4", 4, True)):
        _, f_tr, _ = run_loop(const_data["z0"], proto, w_delta_h1, alpha_opt, beta_opt, k_steps, frozen=frozen)
        z_te, f_te, diag_te = run_loop(test_data["z0"], proto, w_delta_h1, alpha_opt, beta_opt, k_steps, frozen=frozen)
        w_refit = fit_coda(f_tr, const_data["pre_logits"], const_data["targets"])
        res_fixed = evaluate_arm(model, test_data, f_te @ w_coda_h1_k1)
        res_refit = evaluate_arm(model, test_data, f_te @ w_refit)
        align = displacement_alignment(z_te, test_data["z0"], test_data["fut_disp"])
        results["h1_arms"][name] = {
            "fixed_k1": {"all_bits": res_fixed["all"]["bits"], "all_top1": res_fixed["all"]["top1"]},
            "refitted": {"all_bits": res_refit["all"]["bits"], "all_top1": res_refit["all"]["top1"]},
            "alignment": align,
        }
        print(
            f"  h1 {name:9}: FixedK1={res_fixed['all']['bits']:.4f} ({res_fixed['all']['top1']:.2%}) | "
            f"Refit={res_refit['all']['bits']:.4f} ({res_refit['all']['top1']:.2%}) | Align={align}"
        )

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
