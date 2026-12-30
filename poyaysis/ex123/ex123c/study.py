"""ex123c: Signed Temporal Displacement Embeddings for Antipodal Relation Axes.

Tests whether compiling predicate embeddings from signed temporal displacement
  v_w = E[h_after - h_before | w]  (excluding focal word w)
at win=4 and win=12 (mean and whitened), compared against:
  - ppmi_svd (baseline)
  - skew_J_rows (within-story lag 1..32 skew-symmetric co-occurrence)
  - time_shuffled_disp (within-story randomly permuted tokens — null control)
turns antonym pairs (lost/found, broke/fixed) antipodal while keeping independent
relations orthogonal, and improves ex123b's multi-relation joint recovery.
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX123B = Path(__file__).resolve().parent.parent / "ex123b"
EX121 = Path(__file__).resolve().parent.parent.parent / "ex121"
EX117H = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent.parent / "ex117"
for p in (EX123B, EX121, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import segments
from gated_loop import GatedModel, load_model

ROOT = Path(__file__).resolve().parent
PREDS = ("lost", "found", "broke", "fixed", "liked")


def run_slot(seq: List[str], vmap: Dict[str, np.ndarray], rule: str) -> np.ndarray:
    dim = len(next(iter(vmap.values())))
    m = np.zeros(dim, dtype=np.float64)
    for w in seq:
        v = vmap[w]
        m = m + (v - float(v @ m) * v)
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


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def compute_displacement_embeddings(
    model: GatedModel,
    stories: List[List[List[str]]],
    win: int = 12,
    shuffle_tokens: bool = False,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    """Compute v_w = E[h_after - h_before | w] over stories."""
    dim = model.embedding.shape[1]
    vocab_size = len(model.index)
    sums = np.zeros((vocab_size, dim), dtype=np.float64)
    cnts = np.zeros(vocab_size, dtype=np.float64)
    rng = np.random.default_rng(seed)

    for story in stories:
        ids = [model.index[w] for seg in story for w in seg if w in model.index]
        if len(ids) < 2 * win + 1:
            continue
        if shuffle_tokens:
            ids = list(rng.permutation(ids))
        embs = model.embedding[ids]
        # Prefix sums for O(1) window means
        csum = np.vstack([np.zeros((1, dim)), np.cumsum(embs, axis=0)])
        for i in range(win, len(ids) - win):
            h_bef = (csum[i] - csum[i - win]) / win
            h_aft = (csum[i + 1 + win] - csum[i + 1]) / win
            wid = ids[i]
            sums[wid] += (h_aft - h_bef)
            cnts[wid] += 1.0

    valid = cnts >= 5
    means = np.zeros_like(sums)
    means[valid] = sums[valid] / cnts[valid, None]

    # Whitened version using covariance across valid vocab words
    X = means[valid]
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, len(Xc)) + 1e-4 * np.eye(dim)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(eigvals, 1e-6))) @ eigvecs.T
    whitened = (means - X.mean(axis=0, keepdims=True)) @ inv_sqrt

    raw_map = {w: _unit(means[model.index[w]]) for w in PREDS}
    white_map = {w: _unit(whitened[model.index[w]]) for w in PREDS}
    return raw_map, white_map


def compute_skew_J_rows(model: GatedModel, stories: List[List[List[str]]], max_lag: int = 32) -> Dict[str, np.ndarray]:
    """Rows of skew-symmetric within-story co-occurrence J = 0.5*(C - C^T) projected onto PREDS."""
    vocab_size = len(model.index)
    pred_ids = {w: model.index[w] for w in PREDS}
    # Accumulate forward counts for pred_ids against all vocab
    fwd = {w: np.zeros(vocab_size, dtype=np.float64) for w in PREDS}
    bwd = {w: np.zeros(vocab_size, dtype=np.float64) for w in PREDS}
    for story in stories:
        ids = [model.index[w] for seg in story for w in seg if w in model.index]
        n = len(ids)
        for i, wid in enumerate(ids):
            for w, pid in pred_ids.items():
                if wid == pid:
                    for j in range(i + 1, min(n, i + 1 + max_lag)):
                        fwd[w][ids[j]] += 1.0
                    for j in range(max(0, i - max_lag), i):
                        bwd[w][ids[j]] += 1.0
    return {w: _unit(fwd[w] - bwd[w]) for w in PREDS}


def eval_space(vmap: Dict[str, np.ndarray]) -> Dict:
    c_lf = float(vmap["lost"] @ vmap["found"])
    c_bf = float(vmap["broke"] @ vmap["fixed"])
    c_cross = float(
        np.mean([
            abs(float(vmap["lost"] @ vmap["broke"])),
            abs(float(vmap["lost"] @ vmap["fixed"])),
            abs(float(vmap["found"] @ vmap["broke"])),
            abs(float(vmap["found"] @ vmap["fixed"])),
        ])
    )
    c_neu = float(
        np.mean([abs(float(vmap["liked"] @ vmap[w])) for w in ("lost", "found", "broke", "fixed")])
    )

    # ex123b multi-relation joint recovery
    multi_seqs = []
    for p_final, (p1, p2) in ((1.0, ("lost", "found")), (0.0, ("found", "lost"))):
        for i_final, (i1, i2) in ((1.0, ("broke", "fixed")), (0.0, ("fixed", "broke"))):
            multi_seqs.append(([p1, i1, i2, p2], p_final, i_final))
            multi_seqs.append(([i1, p1, p2, i2], p_final, i_final))
            multi_seqs.append(([p1, i1, p2, i2], p_final, i_final))
            multi_seqs.append(([i1, p1, i2, p2], p_final, i_final))

    tr_X, tr_yp, tr_yi = [], [], []
    te_X, te_yp, te_yi = [], [], []
    for idx_s, (seq, yp, yi) in enumerate(multi_seqs):
        vec = run_slot(seq, vmap, "proj_delta")
        if idx_s % 4 < 2:
            tr_X.append(vec); tr_yp.append(yp); tr_yi.append(yi)
        else:
            te_X.append(vec); te_yp.append(yp); te_yi.append(yi)
    tr_X, te_X = np.array(tr_X), np.array(te_X)
    tr_yp, te_yp = np.array(tr_yp), np.array(te_yp)
    tr_yi, te_yi = np.array(tr_yi), np.array(te_yi)

    pp = fit_probe_preds(tr_X, tr_yp, te_X)
    pi = fit_probe_preds(tr_X, tr_yi, te_X)
    return {
        "cos_lost_found": round(c_lf, 3),
        "cos_broke_fixed": round(c_bf, 3),
        "abs_cos_cross": round(c_cross, 3),
        "abs_cos_liked": round(c_neu, 3),
        "joint_acc": round(float(np.mean((pp == te_yp) & (pi == te_yi))), 3),
    }


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    stories = [segments(s) for s in islice(stream, 1500)]

    ppmi_v = {w: _unit(model.embedding[model.index[w]]) for w in PREDS}
    skew_v = compute_skew_J_rows(model, stories)
    disp4_raw, disp4_white = compute_displacement_embeddings(model, stories, win=4)
    disp12_raw, disp12_white = compute_displacement_embeddings(model, stories, win=12)
    shuf12_raw, _ = compute_displacement_embeddings(model, stories, win=12, shuffle_tokens=True)

    spaces = {
        "ppmi_svd": ppmi_v,
        "skew_J_rows": skew_v,
        "disp_w4_raw": disp4_raw,
        "disp_w4_white": disp4_white,
        "disp_w12_raw": disp12_raw,
        "disp_w12_white": disp12_white,
        "time_shuf_w12": shuf12_raw,
    }
    results = {name: eval_space(vmap) for name, vmap in spaces.items()}
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== ex123c Signed Temporal Displacement Embeddings ===")
    for name, r in results.items():
        print(
            f"  {name:16s}: cos(l,f)={r['cos_lost_found']:+.3f} cos(b,f)={r['cos_broke_fixed']:+.3f} "
            f"|cross|={r['abs_cos_cross']:.3f} |liked|={r['abs_cos_liked']:.3f} | joint={r['joint_acc']:.3f}"
        )


if __name__ == "__main__":
    main()
