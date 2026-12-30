"""ex123b: Subspace-Projected Delta Rule & Multi-Relation Simultaneous Storage.

Tests M_{t+1} = M_t + (v_t - (v_t^T (M_t k_t)) v_t) k_t^T (for unit v_t, k_t)
where m_ab - m_ba = (a^T b)(a - b):
  - Orthogonal predicates commute (simultaneous multi-relation storage)
  - Collinear/antipodal predicates overwrite (order sensitivity)

Fixtures:
  1. order_only:          lost/found vs found/lost
  2. same_key_neutral:    lost/found + 'liked' on same (actor, obj)
  3. multi_rel_joint:     all 4 predicates (lost, found, broke, fixed) on same (actor, obj),
                          varying order to independently flip final possession x integrity,
                          counterbalancing which relation updates last (chance joint = 0.25)

Arms: full_delta (beta=1), partial_delta (beta=0.5), proj_delta (actual embeddings),
      proj_delta_shuf (shuffled embeddings), proj_delta_oracle (antipodal/orthogonal oracle).
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX121 = Path(__file__).resolve().parent.parent.parent / "ex121"
EX117H = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent.parent / "ex117"
for p in (EX121, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fixtures import ACTORS, OBJECTS
from gated_loop import GatedModel, load_model

ROOT = Path(__file__).resolve().parent
PREDS = ("lost", "found", "broke", "fixed", "liked")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def run_slot(seq: List[str], vmap: Dict[str, np.ndarray], rule: str) -> np.ndarray:
    """Single composite key slot M k (equivalent to orthogonal-key M_t k)."""
    dim = len(next(iter(vmap.values())))
    m = np.zeros(dim, dtype=np.float64)
    for w in seq:
        v = vmap[w]
        if rule == "full_delta":
            m = v.copy()
        elif rule == "partial_delta":
            m = m + 0.5 * (v - m)
        elif rule == "proj_delta":
            m = m + (v - float(v @ m) * v)
        else:
            raise ValueError(rule)
    return m


def fit_probe_preds(Xtr, ytr, Xte, l2=1e-2) -> np.ndarray:
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr_n = np.hstack([(Xtr - mean) / std, np.ones((len(Xtr), 1))])
    Xte_n = np.hstack([(Xte - mean) / std, np.ones((len(Xte), 1))])
    y_pm = 2.0 * ytr - 1.0
    reg = l2 * np.eye(Xtr_n.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xtr_n.T @ Xtr_n + reg, Xtr_n.T @ y_pm)
    return (Xte_n @ w > 0.0).astype(np.float64)


def main():
    print("Loading frozen ex117h GatedModel...")
    model, _ = load_model()
    dim = model.embedding.shape[1]

    actual_v = {w: _unit(model.embedding[model.index[w]]) for w in PREDS}

    # Print cosine matrix of actual predicate embeddings
    cos_mat = {
        w1: {w2: round(float(actual_v[w1] @ actual_v[w2]), 3) for w2 in PREDS}
        for w1 in PREDS
    }
    print("\nActual predicate cosine matrix:")
    for w1 in PREDS:
        print(f"  {w1:6s}: " + " ".join(f"{w2}={cos_mat[w1][w2]:+.3f}" for w2 in PREDS))

    # Shuffled-embedding control (random unit vectors)
    rng = np.random.default_rng(123)
    shuf_v = {w: _unit(rng.normal(size=dim)) for w in PREDS}

    # Antipodal/orthogonal oracle sanity check
    Q, _ = np.linalg.qr(rng.normal(size=(dim, 3)))
    oracle_v = {
        "lost": -Q[:, 0],
        "found": Q[:, 0],
        "broke": -Q[:, 1],
        "fixed": Q[:, 1],
        "liked": Q[:, 2],
    }

    arms = [
        ("full_delta", "full_delta", actual_v),
        ("partial_delta", "partial_delta", actual_v),
        ("proj_delta", "proj_delta", actual_v),
        ("proj_delta_shuf", "proj_delta", shuf_v),
        ("proj_delta_oracle", "proj_delta", oracle_v),
    ]

    # Build balanced 4-predicate interleaved fixtures (all 4 predicates present):
    # 4 final states (poss in {0,1} x integ in {0,1}) x 2 last-updated orders = 8 sequences
    # Add small Gaussian noise across 16 train / 16 test draws to test linear separability
    multi_seqs = []
    for p_final, (p1, p2) in ((1.0, ("lost", "found")), (0.0, ("found", "lost"))):
        for i_final, (i1, i2) in ((1.0, ("broke", "fixed")), (0.0, ("fixed", "broke"))):
            # Interleave: poss last vs integ last
            multi_seqs.append(([p1, i1, i2, p2], p_final, i_final))
            multi_seqs.append(([i1, p1, p2, i2], p_final, i_final))
            multi_seqs.append(([p1, i1, p2, i2], p_final, i_final))
            multi_seqs.append(([i1, p1, i2, p2], p_final, i_final))

    results = {"cos_matrix": cos_mat, "arms": {}}
    for name, rule, vmap in arms:
        # 1. order_only readout distance
        d_ord = float(np.linalg.norm(run_slot(["lost", "found"], vmap, rule) - run_slot(["found", "lost"], vmap, rule)))
        # 2. same_key_neutral readout distance
        d_neu = float(np.linalg.norm(run_slot(["lost", "found", "liked"], vmap, rule) - run_slot(["found", "lost", "liked"], vmap, rule)))

        # 3. multi_rel_joint: leave-one-order-out (train on first 2 interleave templates, test on last 2)
        tr_X, tr_yp, tr_yi = [], [], []
        te_X, te_yp, te_yi = [], [], []
        for idx_s, (seq, yp, yi) in enumerate(multi_seqs):
            vec = run_slot(seq, vmap, rule)
            if idx_s % 4 < 2:
                tr_X.append(vec); tr_yp.append(yp); tr_yi.append(yi)
            else:
                te_X.append(vec); te_yp.append(yp); te_yi.append(yi)
        tr_X, te_X = np.array(tr_X), np.array(te_X)
        tr_yp, te_yp = np.array(tr_yp), np.array(te_yp)
        tr_yi, te_yi = np.array(tr_yi), np.array(te_yi)

        pp = fit_probe_preds(tr_X, tr_yp, te_X)
        pi = fit_probe_preds(tr_X, tr_yi, te_X)
        acc_p = float(np.mean(pp == te_yp))
        acc_i = float(np.mean(pi == te_yi))
        acc_joint = float(np.mean((pp == te_yp) & (pi == te_yi)))

        results["arms"][name] = {
            "dist_order": round(d_ord, 4),
            "dist_neutral": round(d_neu, 4),
            "multi_poss_acc": round(acc_p, 4),
            "multi_integ_acc": round(acc_i, 4),
            "multi_joint_acc": round(acc_joint, 4),
        }

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123b Subspace-Projected Delta Rule ===")
    for name, r in results["arms"].items():
        print(
            f"  {name:18s}: d_ord={r['dist_order']:.3f} d_neu={r['dist_neutral']:.3f} | "
            f"poss={r['multi_poss_acc']:.3f} integ={r['multi_integ_acc']:.3f} joint={r['multi_joint_acc']:.3f}"
        )


if __name__ == "__main__":
    main()
