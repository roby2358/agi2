"""ex129c: Zero-Gradient Cross-World Analogical Structure Mapping (D4 Intertwining).

Tests whether a purely calculated 64x64 matrix-space loop can solve analogies
[A -> B] :: [C -> ?] across two independently encoded worlds (zero shared
tokens, disjoint identity codes, matched immediate degree, counterfactual role
swaps, reversed source queries B vs X, and D8 isomorphic abstention).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

WHITMAN_DIR = Path("/work/whitman")
sys.path.insert(0, str(WHITMAN_DIR))

from compiler import MODEL as WHITMAN_WEIGHTS

OUT_DIR = Path(__file__).resolve().parent


def write_pdelta(mat, key, val, beta=1.0):
    """Projected-Delta write: M <- M + beta * (v - (v^T M k) v) k^T."""
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def build_world_matrix(codes, edges, distractors, rng):
    dim = codes.shape[1]
    mat = np.zeros((dim, dim), dtype=np.float64)
    all_edges = list(edges) + list(distractors)
    rng.shuffle(all_edges)
    for u, v in all_edges:
        write_pdelta(mat, codes[u], codes[v], beta=1.0)
    return mat


def norm_frob(x):
    n = float(np.linalg.norm(x, "fro"))
    return x / max(n, 1e-12)


def solve_correspondence(ms, mt, s0, arm):
    """Compute 64x64 cross-world correspondence S from anchor S0 = c_A c_C^T."""
    lam = 0.5
    if arm == "A_1hop":
        return norm_frob(ms @ s0 @ mt.T)
    if arm == "B_fwd_K5":
        s = s0.copy()
        for _ in range(5):
            s = norm_frob(s0 + lam * (ms @ s @ mt.T))
        return s
    if arm == "H_frozen_K5":
        step0 = ms @ s0 @ mt.T + ms.T @ s0 @ mt
        s = s0.copy()
        for _ in range(5):
            s = norm_frob(s0 + lam * step0)
        return s
    if arm.startswith("bidir_K"):
        k = int(arm.split("K")[1])
        s = s0.copy()
        for _ in range(k):
            s = norm_frob(s0 + lam * (ms @ s @ mt.T + ms.T @ s @ mt))
        return s
    if arm == "I_D4_intertwiner":
        # Iterative solver for min_S 0.5||M_S S - S M_T||_F^2 + 0.5||M_S^T S - S M_T^T||_F^2 + 0.5*gamma||S - S0||_F^2
        # Gradient: (M_S^T M_S + M_S M_S^T) S + S (M_T M_T^T + M_T^T M_T) - 2(M_S^T S M_T + M_S S M_T^T) + gamma(S - S0)
        gamma = 0.25
        a_l = ms.T @ ms + ms @ ms.T
        a_r = mt @ mt.T + mt.T @ mt
        # Step size bounded by 1 / Lipschitz constant
        lip = float(np.linalg.norm(a_l, 2) + np.linalg.norm(a_r, 2) + 4.0 * np.linalg.norm(ms, 2) * np.linalg.norm(mt, 2) + gamma)
        eta = 0.9 / max(lip, 1e-6)
        s = s0.copy()
        for _ in range(40):
            grad = a_l @ s + s @ a_r - 2.0 * (ms.T @ s @ mt + ms @ s @ mt.T) + gamma * (s - s0)
            s = s - eta * grad
        return norm_frob(s)
    raise ValueError(f"Unknown arm: {arm}")


def eval_level(codes, pool, level, arms, n_episodes=150, n_distractors=4, seed=1293):
    """Evaluate counterfactual role-swap + reversed-query analogy or D8 symmetric abstention."""
    rng = np.random.default_rng(seed)
    stats = {
        a: {
            "acc": 0,
            "acc_B": 0,
            "acc_X": 0,
            "both_world_both_query": 0,
            "abstain": 0,
            "abs_margin_sum": 0.0,
            "n_trials": 0,
        }
        for a in arms
    }

    for _ in range(n_episodes):
        # Allocate disjoint tokens for Source, Target, and distractors.
        need = 14 + 4 * n_distractors
        toks = rng.choice(pool, size=need, replace=False)
        # Source entities: A, B, X, U, V, W, R_s
        A, B, X, U, V, W, Rs = toks[0:7]
        # Target entities: C, D, Y, P, Q, T_t, S_t
        C, D, Y, P, Q, Tt, St = toks[7:14]
        dist_s = [(toks[14 + 2 * j], toks[14 + 2 * j + 1]) for j in range(n_distractors)]
        dist_t = [(toks[14 + 2 * n_distractors + 2 * j], toks[14 + 2 * n_distractors + 2 * j + 1]) for j in range(n_distractors)]

        if level == "L1_depth":
            src_edges = [(A, B), (B, U), (A, X), (X, V), (V, W)]
            worlds = [
                ([(C, D), (D, P), (C, Y), (Y, Q), (Q, Tt)], D, Y),
                ([(C, D), (D, P), (P, Tt), (C, Y), (Y, Q)], Y, D),
            ]
        elif level == "L2_orientation":
            src_edges = [(A, B), (B, U), (U, Rs), (A, X), (X, V), (W, V)]
            worlds = [
                ([(C, D), (D, P), (P, St), (C, Y), (Y, Q), (Tt, Q)], D, Y),
                ([(C, D), (D, P), (St, P), (C, Y), (Y, Q), (Q, Tt)], Y, D),
            ]
        elif level == "L3_D8_symmetric":
            src_edges = [(A, B), (B, U), (A, X), (X, V), (V, W)]
            worlds = [([(C, D), (D, P), (P, St), (C, Y), (Y, Q), (Q, Tt)], D, Y)]
        else:
            raise ValueError(level)

        ms = build_world_matrix(codes, src_edges, dist_s, rng)
        s0 = np.outer(codes[A], codes[C])

        ep_ok = {a: True for a in arms}
        for tgt_edges, ans_B, ans_X in worlds:
            mt = build_world_matrix(codes, tgt_edges, dist_t, rng)
            for arm in arms:
                s_mat = solve_correspondence(ms, mt, s0, arm)
                for q_name, q_id, true_id, alt_id in (("B", B, ans_B, ans_X), ("X", X, ans_X, ans_B)):
                    r = s_mat.T @ codes[q_id]
                    s_true = float(r @ codes[true_id])
                    s_alt = float(r @ codes[alt_id])
                    m = (s_true - s_alt) / (abs(s_true) + abs(s_alt) + 1e-12)
                    st = stats[arm]
                    st["n_trials"] += 1
                    st["abs_margin_sum"] += abs(m)
                    if abs(m) < 0.05:
                        st["abstain"] += 1
                    ok = s_true > s_alt
                    if ok:
                        st["acc"] += 1
                        st[f"acc_{q_name}"] += 1
                    else:
                        ep_ok[arm] = False

        for arm in arms:
            if ep_ok[arm]:
                stats[arm]["both_world_both_query"] += 1

    out = {}
    for a, st in stats.items():
        n = max(st["n_trials"], 1)
        out[a] = {
            "acc": st["acc"] / n,
            "acc_B": st["acc_B"] / (n / 2),
            "acc_X": st["acc_X"] / (n / 2),
            "both_world_both_query": st["both_world_both_query"] / n_episodes,
            "abstain_rate": st["abstain"] / n,
            "mean_abs_margin": st["abs_margin_sum"] / n,
        }
    return out


def main():
    t0 = time.time()
    with np.load(WHITMAN_WEIGHTS) as bank:
        d27_codes = bank["id_codes"].astype(np.float64)
        ppmi_codes = bank["proj_unit"][:, :64].astype(np.float64)
        ppmi_codes /= np.linalg.norm(ppmi_codes, axis=1, keepdims=True).clip(1e-12)
        ppmi_codes[0] = 0.0
        content_ids = np.where(bank["proj_idf"].astype(np.float64) >= 0.70)[0]
        content_ids = content_ids[content_ids != 0]

    rng = np.random.default_rng(42)
    rand_codes = rng.normal(size=d27_codes.shape)
    rand_codes /= np.linalg.norm(rand_codes, axis=1, keepdims=True).clip(1e-12)
    rand_codes[0] = 0.0

    # Exact 64x64 orthonormal basis for diagnostic ceiling & exact D8 symmetry check.
    ortho_codes = np.eye(64, dtype=np.float64)
    ortho_pool = np.arange(64)

    arms = ["A_1hop", "B_fwd_K5", "bidir_K1", "bidir_K3", "bidir_K5", "H_frozen_K5", "I_D4_intertwiner"]
    levels = ["L1_depth", "L2_orientation", "L3_D8_symmetric"]
    codebooks = [
        ("Ortho_64D", ortho_codes, ortho_pool),
        ("D27_compiled", d27_codes, content_ids),
        ("Random_64D", rand_codes, content_ids),
        ("PPMI_SVD_64D", ppmi_codes, content_ids),
    ]

    all_results = {}
    for cb_name, cmat, pool in codebooks:
        print(f"\n================ [{cb_name}] ================")
        all_results[cb_name] = {}
        for lvl in levels:
            res = eval_level(cmat, pool, lvl, arms, n_episodes=150, n_distractors=4)
            all_results[cb_name][lvl] = res
            print(f"\n  {lvl}:")
            for a in arms:
                r = res[a]
                if lvl == "L3_D8_symmetric":
                    print(f"    {a:17}: abstain={r['abstain_rate']:6.1%} | mean_|m|={r['mean_abs_margin']:.4f}")
                else:
                    print(
                        f"    {a:17}: acc={r['acc']:6.1%} (B={r['acc_B']:5.1%}, X={r['acc_X']:5.1%}) | "
                        f"4/4_rev={r['both_world_both_query']:6.1%} | |m|={r['mean_abs_margin']:.3f}"
                    )

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
