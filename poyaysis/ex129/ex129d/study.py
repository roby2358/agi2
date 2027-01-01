"""ex129d: Exploring M_S and M_T — Zero-Anchor, Multi-Relation, and Analogical Projection.

Three zero-gradient tests of 64x64 cross-world D4 intertwining:
1. Part 1 (Raw-stream extraction + Zero-Anchor vs. Single-Anchor): Extract M_S, M_T
   directly from token streams (no hand-supplied edges) and test whether spectral
   signature initialization solves full role mapping (4 roles) with ZERO anchors.
2. Part 2 (Multi-Relation Typed D4 Intertwining): Graphs that are completely
   symmetric when untyped (forcing D8 abstention), solved by joint multi-relation
   D4 intertwining over (M_S^(1), M_S^(2)) and (M_T^(1), M_T^(2)).
3. Part 3 (Analogical Forward Projection): Transfer a missing edge from M_S into
   an incomplete M_T via M_T_proj = S^T M_S S and decode via codebook similarity.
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
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def norm_frob(x):
    n = float(np.linalg.norm(x, "fro"))
    return x / max(n, 1e-12)


def solve_d4_multi(ms_list, mt_list, s0, gamma=0.25, steps=50):
    """Minimize sum_r (0.5||M_S^(r) S - S M_T^(r)||_F^2 + 0.5||M_S^(r)^T S - S M_T^(r)^T||_F^2) + 0.5*gamma||S - S0||_F^2."""
    d = s0.shape[0]
    a_l = np.zeros((d, d), dtype=np.float64)
    a_r = np.zeros((d, d), dtype=np.float64)
    lip = gamma
    for ms, mt in zip(ms_list, mt_list):
        a_l += ms.T @ ms + ms @ ms.T
        a_r += mt @ mt.T + mt.T @ mt
        lip += 4.0 * float(np.linalg.norm(ms, 2) * np.linalg.norm(mt, 2))
    lip += float(np.linalg.norm(a_l, 2) + np.linalg.norm(a_r, 2))
    eta = 0.9 / max(lip, 1e-6)
    s = s0.copy()
    for _ in range(steps):
        cross = np.zeros((d, d), dtype=np.float64)
        for ms, mt in zip(ms_list, mt_list):
            cross += ms.T @ s @ mt + ms @ s @ mt.T
        grad = a_l @ s + s @ a_r - 2.0 * cross + gamma * (s - s0)
        s = s - eta * grad
    return norm_frob(s)


def structural_sig(mat, code):
    """Coordinate-free structural signature phi_M(x) surviving arbitrary identity relabeling."""
    m1 = mat @ code
    mt1 = mat.T @ code
    m2 = mat @ m1
    mt2 = mat.T @ mt1
    return np.array(
        [
            float(np.linalg.norm(m1)),
            float(np.linalg.norm(mt1)),
            float(np.linalg.norm(m2)),
            float(np.linalg.norm(mt2)),
        ],
        dtype=np.float64,
    )


def zero_anchor_init(codes, src_ids, tgt_ids, ms, mt, tau=0.25):
    """Build zero-anchor S0 from structural signature similarity between active tokens."""
    d = codes.shape[1]
    s0 = np.zeros((d, d), dtype=np.float64)
    s_sigs = np.array([structural_sig(ms, codes[i]) for i in src_ids])
    t_sigs = np.array([structural_sig(mt, codes[j]) for j in tgt_ids])
    for a_i, u in enumerate(src_ids):
        dists = np.sum((t_sigs - s_sigs[a_i]) ** 2, axis=1)
        w = np.exp(-dists / tau)
        w /= max(float(w.sum()), 1e-12)
        for b_j, v in enumerate(tgt_ids):
            s0 += w[b_j] * np.outer(codes[u], codes[v])
    return norm_frob(s0)


def extract_from_stream(codes, stream):
    """Autonomous extraction: build M directly from consecutive tokens in a raw stream."""
    d = codes.shape[1]
    mat = np.zeros((d, d), dtype=np.float64)
    for u, v in zip(stream[:-1], stream[1:]):
        if u != v:
            write_pdelta(mat, codes[u], codes[v], beta=1.0)
    return mat


def run_part1_stream_and_zero_anchor(codes, pool, n_episodes=150, seed=1294):
    """Part 1: Autonomous stream extraction + Zero-Anchor vs Single-Anchor full 4-role mapping."""
    rng = np.random.default_rng(seed)
    res = {"single_anchor": {"role_acc": 0, "all4_exact": 0}, "zero_anchor": {"role_acc": 0, "all4_exact": 0}}
    total_roles = 0

    for _ in range(n_episodes):
        # 5 distinct roles per world: Protagonist (P), Item (I), Place (L), Helper (H), Tool (T)
        # Stream structure (asymmetric so every role has a unique relational position):
        #   P -> I -> L ; P -> H -> T ; H -> I
        toks = rng.choice(pool, size=10, replace=False)
        sP, sI, sL, sH, sT = toks[:5]
        tP, tI, tL, tH, tT = toks[5:]
        src_roles = [sP, sI, sL, sH, sT]
        tgt_roles = [tP, tI, tL, tH, tT]

        # Build M_S and M_T directly from raw sequential clause streams (zero hand-supplied edges).
        src_clauses = [[sP, sI, sL], [sP, sH, sT], [sH, sI]]
        tgt_clauses = [[tP, tI, tL], [tP, tH, tT], [tH, tI]]
        rng.shuffle(src_clauses)
        rng.shuffle(tgt_clauses)

        d = codes.shape[1]
        ms = np.zeros((d, d), dtype=np.float64)
        mt = np.zeros((d, d), dtype=np.float64)
        for cl in src_clauses:
            ms += extract_from_stream(codes, cl)
        for cl in tgt_clauses:
            mt += extract_from_stream(codes, cl)
        # Normalize to unit edge scale via P-delta re-extraction on unique edges
        ms = np.zeros((d, d), dtype=np.float64)
        mt = np.zeros((d, d), dtype=np.float64)
        for cl in src_clauses:
            for u, v in zip(cl[:-1], cl[1:]):
                write_pdelta(ms, codes[u], codes[v], beta=1.0)
        for cl in tgt_clauses:
            for u, v in zip(cl[:-1], cl[1:]):
                write_pdelta(mt, codes[u], codes[v], beta=1.0)

        s0_single = np.outer(codes[sP], codes[tP])
        s0_zero = zero_anchor_init(codes, src_roles, tgt_roles, ms, mt)

        for mode, s0 in (("single_anchor", s0_single), ("zero_anchor", s0_zero)):
            s_mat = solve_d4_multi([ms], [mt], s0, gamma=0.25, steps=50)
            # Test decoding the 4 non-anchor roles (I, L, H, T) among all 5 target roles.
            tgt_mat = codes[tgt_roles]
            exact = True
            for idx in range(1, 5):
                r = s_mat.T @ codes[src_roles[idx]]
                pred = int(np.argmax(tgt_mat @ r))
                if pred == idx:
                    res[mode]["role_acc"] += 1
                else:
                    exact = False
            if exact:
                res[mode]["all4_exact"] += 1
        total_roles += 4

    return {
        m: {
            "role_acc": res[m]["role_acc"] / total_roles,
            "all4_exact": res[m]["all4_exact"] / n_episodes,
        }
        for m in res
    }


def run_part2_multi_relation(codes, pool, n_episodes=150, seed=1295):
    """Part 2: Symmetric untyped graph broken cleanly by multi-relation typed (M^(1), M^(2)) D4."""
    rng = np.random.default_rng(seed)
    stats = {"untyped_D4": {"acc": 0, "both_rev": 0}, "typed_multi_D4": {"acc": 0, "both_rev": 0}}
    d = codes.shape[1]

    for _ in range(n_episodes):
        toks = rng.choice(pool, size=10, replace=False)
        A, B, X, U, V = toks[:5]
        C, D, Y, P, Q = toks[5:]

        # Untyped graph is IDENTICAL on both branches: A->B->U and A->X->V (symmetric!)
        # Typed relations distinguish them:
        #   Rel 1 (carries): A->B, B->U, A->X
        #   Rel 2 (helps):   X->V
        ms1 = np.zeros((d, d), dtype=np.float64)
        ms2 = np.zeros((d, d), dtype=np.float64)
        for u, v in [(A, B), (B, U), (A, X)]:
            write_pdelta(ms1, codes[u], codes[v], beta=1.0)
        write_pdelta(ms2, codes[X], codes[V], beta=1.0)
        ms_untyped = ms1 + ms2

        s0 = np.outer(codes[A], codes[C])
        worlds = [
            ([(C, D), (D, P), (C, Y)], [(Y, Q)], D, Y),
            ([(C, D), (C, Y), (Y, Q)], [(D, P)], Y, D),
        ]

        ep_ok = {"untyped_D4": True, "typed_multi_D4": True}
        for r1_edges, r2_edges, ans_B, ans_X in worlds:
            mt1 = np.zeros((d, d), dtype=np.float64)
            mt2 = np.zeros((d, d), dtype=np.float64)
            for u, v in r1_edges:
                write_pdelta(mt1, codes[u], codes[v], beta=1.0)
            for u, v in r2_edges:
                write_pdelta(mt2, codes[u], codes[v], beta=1.0)
            mt_untyped = mt1 + mt2

            s_un = solve_d4_multi([ms_untyped], [mt_untyped], s0)
            s_ty = solve_d4_multi([ms1, ms2], [mt1, mt2], s0)

            for name, sm in (("untyped_D4", s_un), ("typed_multi_D4", s_ty)):
                for q_id, true_id, alt_id in ((B, ans_B, ans_X), (X, ans_X, ans_B)):
                    r = sm.T @ codes[q_id]
                    ok = float(r @ codes[true_id]) > float(r @ codes[alt_id])
                    if ok:
                        stats[name]["acc"] += 1
                    else:
                        ep_ok[name] = False

        for name in stats:
            if ep_ok[name]:
                stats[name]["both_rev"] += 1

    return {
        k: {"acc": v["acc"] / (4 * n_episodes), "4/4_rev": v["both_rev"] / n_episodes}
        for k, v in stats.items()
    }


def run_part3_analogical_projection(codes, pool, n_episodes=150, seed=1296):
    """Part 3: Complete a missing edge in Target M_T by projecting M_S via S^T M_S S."""
    rng = np.random.default_rng(seed)
    hit_direct = 0
    hit_projected = 0
    d = codes.shape[1]

    for _ in range(n_episodes):
        toks = rng.choice(pool, size=10, replace=False)
        sP, sI, sL, sH, sT = toks[:5]
        tP, tI, tL, tH, tT = toks[5:]
        tgt_roles = [tP, tI, tL, tH, tT]

        # Complete Source: P->I->L, P->H->T, H->I, and the target-to-project edge: T->L (Tool fixes Place)
        ms = np.zeros((d, d), dtype=np.float64)
        for u, v in [(sP, sI), (sI, sL), (sP, sH), (sH, sT), (sH, sI), (sT, sL)]:
            write_pdelta(ms, codes[u], codes[v], beta=1.0)

        # Incomplete Target: MISSING (tT -> tL)!
        mt = np.zeros((d, d), dtype=np.float64)
        for u, v in [(tP, tI), (tI, tL), (tP, tH), (tH, tT), (tH, tI)]:
            write_pdelta(mt, codes[u], codes[v], beta=1.0)

        s0 = np.outer(codes[sP], codes[tP])
        s_mat = solve_d4_multi([ms], [mt], s0, gamma=0.25, steps=50)

        # Direct query on incomplete M_T with tT (should fail since tT->tL is missing)
        r_dir = mt @ codes[tT]
        # Analogical forward projection: M_T_proj = S^T M_S S
        mt_proj = s_mat.T @ ms @ s_mat
        r_proj = mt_proj @ codes[tT]

        tgt_mat = codes[tgt_roles]
        if int(np.argmax(tgt_mat @ r_dir)) == 2:  # index 2 is tL
            hit_direct += 1
        if int(np.argmax(tgt_mat @ r_proj)) == 2:
            hit_projected += 1

    return {
        "direct_incomplete_MT_acc": hit_direct / n_episodes,
        "projected_ST_MS_S_acc": hit_projected / n_episodes,
    }


def main():
    t0 = time.time()
    with np.load(WHITMAN_WEIGHTS) as bank:
        d27_codes = bank["id_codes"].astype(np.float64)
        content_ids = np.where(bank["proj_idf"].astype(np.float64) >= 0.70)[0]
        content_ids = content_ids[content_ids != 0]

    ortho_codes = np.eye(64, dtype=np.float64)
    ortho_pool = np.arange(64)

    results = {}
    for cb_name, cmat, pool in (("Ortho_64D", ortho_codes, ortho_pool), ("D27_compiled", d27_codes, content_ids)):
        print(f"\n================ [{cb_name}] ================")
        p1 = run_part1_stream_and_zero_anchor(cmat, pool)
        p2 = run_part2_multi_relation(cmat, pool)
        p3 = run_part3_analogical_projection(cmat, pool)
        results[cb_name] = {"part1_stream_zero_anchor": p1, "part2_multi_relation": p2, "part3_projection": p3}

        print(f"  Part 1 (Raw stream, 4 roles):")
        print(f"    single_anchor: role_acc={p1['single_anchor']['role_acc']:.1%} | all4_exact={p1['single_anchor']['all4_exact']:.1%}")
        print(f"    zero_anchor  : role_acc={p1['zero_anchor']['role_acc']:.1%} | all4_exact={p1['zero_anchor']['all4_exact']:.1%}")
        print(f"  Part 2 (Multi-relation typed D4 on untyped-symmetric graph):")
        print(f"    untyped_D4    : acc={p2['untyped_D4']['acc']:.1%} | 4/4_rev={p2['untyped_D4']['4/4_rev']:.1%}")
        print(f"    typed_multi_D4: acc={p2['typed_multi_D4']['acc']:.1%} | 4/4_rev={p2['typed_multi_D4']['4/4_rev']:.1%}")
        print(f"  Part 3 (Analogical forward projection of missing edge tT -> tL):")
        print(f"    direct_incomplete_MT: {p3['direct_incomplete_MT_acc']:.1%}")
        print(f"    projected S^T M_S S : {p3['projected_ST_MS_S_acc']:.1%}")

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
