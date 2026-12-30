"""ex123d: Pure-Stream Dual-Space Projected Delta Memory across 3 Syntactic Regimes.

Keys k_t live in identity/topical space (PPMI-SVD or orthogonal token-IDs).
Values v_t live in signed 4-token temporal displacement space (disp_w4_raw).
Memory M_t uses subspace-projected delta rule on EVERY adjacent token pair (no parser):
  M_{t+1} = M_t + (v_t - (v_t^T (M_t k_t)) v_t) k_t^T

Crosses 3 syntactic regimes:
  1. adjacent:     "lily found her boat ."
  2. separated:    "lily quickly found her boat ."
  3. intervening:  "lily near ben found her boat ."
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List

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

from dialogue import segments, words
from fixtures import ACTORS, LONG_FILLER, OBJECTS
from gated_loop import GatedModel, load_model

ROOT = Path(__file__).resolve().parent


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def compute_all_disp4(model: GatedModel, stories: List[List[List[str]]], win: int = 4) -> np.ndarray:
    dim = model.embedding.shape[1]
    V = len(model.index)
    sums = np.zeros((V, dim), dtype=np.float64)
    cnts = np.zeros(V, dtype=np.float64)
    for story in stories:
        ids = [model.index[w] for seg in story for w in seg if w in model.index]
        if len(ids) < 2 * win + 1:
            continue
        embs = model.embedding[ids]
        csum = np.vstack([np.zeros((1, dim)), np.cumsum(embs, axis=0)])
        for i in range(win, len(ids) - win):
            h_bef = (csum[i] - csum[i - win]) / win
            h_aft = (csum[i + 1 + win] - csum[i + 1]) / win
            sums[ids[i]] += (h_aft - h_bef)
            cnts[ids[i]] += 1.0
    out = np.zeros_like(sums)
    valid = cnts >= 3
    out[valid] = sums[valid] / cnts[valid, None]
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(norms > 1e-8, out / np.maximum(norms, 1e-8), 0.0)
    return out


def stream_memory(
    ids: List[int],
    K_table: np.ndarray,
    V_table: np.ndarray,
    rule: str,
) -> np.ndarray:
    dim_v = V_table.shape[1]
    dim_k = K_table.shape[1]
    M = np.zeros((dim_v, dim_k), dtype=np.float64)
    for i in range(len(ids) - 1):
        k = K_table[ids[i]]
        v = V_table[ids[i + 1]]
        if np.linalg.norm(k) < 1e-8 or np.linalg.norm(v) < 1e-8:
            continue
        if rule == "additive":
            M += np.outer(v, k)
        elif rule == "proj_delta":
            mk = M @ k
            M += np.outer(v - float(v @ mk) * v, k)
    return M


def fit_probe(Xtr, ytr, Xte, l2=1.0) -> np.ndarray:
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr_n = np.hstack([(Xtr - mean) / std, np.ones((len(Xtr), 1))])
    Xte_n = np.hstack([(Xte - mean) / std, np.ones((len(Xte), 1))])
    y_pm = 2.0 * ytr - 1.0
    reg = l2 * np.eye(Xtr_n.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xtr_n.T @ Xtr_n + reg, Xtr_n.T @ y_pm)
    return (Xte_n @ w > 0.0).astype(np.float64)


def build_cases(model: GatedModel, actor_pairs, obj_pairs, syntax: str):
    cases = []
    for (a1, _, p1), (a2, _, p2) in actor_pairs:
        for o1, o2 in obj_pairs:
            for y_poss, (v1, v2) in ((1.0, ("lost", "found")), (0.0, ("found", "lost"))):
                for y_integ, (i1, i2) in ((1.0, ("broke", "fixed")), (0.0, ("fixed", "broke"))):
                    def fmt(actor, other, poss, verb, obj):
                        if syntax == "adjacent":
                            return f"{actor} {verb} {poss} {obj} ."
                        if syntax == "separated":
                            return f"{actor} quickly {verb} {poss} {obj} ."
                        if syntax == "intervening":
                            return f"{actor} near {other} {verb} {poss} {obj} ."
                        raise ValueError(syntax)

                    sent = " ".join([
                        fmt(a1, a2, p1, v1, o1),
                        fmt(a1, a2, p1, i1, o1),
                        fmt(a2, a1, p2, "lost", o2),
                        fmt(a1, a2, p1, i2, o1),
                        fmt(a1, a2, p1, v2, o1),
                        f"{a1} liked {p1} {o1} .",
                        LONG_FILLER,
                    ])
                    ids = [model.index[w] for w in words(sent) if w in model.index]
                    cases.append((ids, model.index[a1], model.index[a2], y_poss, y_integ))
    return cases


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    stories = [segments(s) for s in islice(stream, 1200)]
    dim = model.embedding.shape[1]
    V = len(model.index)

    ppmi_unit = model.embedding / np.maximum(np.linalg.norm(model.embedding, axis=1, keepdims=True), 1e-8)
    disp4 = compute_all_disp4(model, stories, win=4)
    rng = np.random.default_rng(123)
    shuf_disp4 = disp4[rng.permutation(V)]
    # Orthogonal-like random unit keys in dim=64 (low cross-talk)
    ortho_keys = rng.normal(size=(V, dim))
    ortho_keys /= np.maximum(np.linalg.norm(ortho_keys, axis=1, keepdims=True), 1e-8)

    arms = [
        ("ppmi_additive", ppmi_unit, ppmi_unit, "additive"),
        ("ppmi_proj_delta", ppmi_unit, ppmi_unit, "proj_delta"),
        ("dual_ppmi_disp4_proj", ppmi_unit, disp4, "proj_delta"),
        ("dual_ortho_disp4_proj", ortho_keys, disp4, "proj_delta"),
        ("dual_shuf_disp4_proj", ppmi_unit, shuf_disp4, "proj_delta"),
    ]

    tr_actors = [(ACTORS[0], ACTORS[1]), (ACTORS[2], ACTORS[3])]
    te_actors = [(ACTORS[4], ACTORS[5]), (ACTORS[6], ACTORS[7])]
    tr_objs = [(OBJECTS[0], OBJECTS[1]), (OBJECTS[2], OBJECTS[3])]
    te_objs = [(OBJECTS[4], OBJECTS[5]), (OBJECTS[6], OBJECTS[7])]

    results = {}
    for syntax in ("adjacent", "separated", "intervening"):
        tr_cases = build_cases(model, tr_actors, tr_objs, syntax)
        te_cases = build_cases(model, te_actors, te_objs, syntax)
        results[syntax] = {}
        for name, K_tab, V_tab, rule in arms:
            Xtr = np.array([stream_memory(ids, K_tab, V_tab, rule) @ K_tab[a1] for ids, a1, _, _, _ in tr_cases])
            Xte = np.array([stream_memory(ids, K_tab, V_tab, rule) @ K_tab[a1] for ids, a1, _, _, _ in te_cases])
            Xte_wrong = np.array([stream_memory(ids, K_tab, V_tab, rule) @ K_tab[a2] for ids, _, a2, _, _ in te_cases])
            tr_yp = np.array([yp for _, _, _, yp, _ in tr_cases])
            tr_yi = np.array([yi for _, _, _, _, yi in tr_cases])
            te_yp = np.array([yp for _, _, _, yp, _ in te_cases])
            te_yi = np.array([yi for _, _, _, _, yi in te_cases])

            pp = fit_probe(Xtr, tr_yp, Xte)
            pi = fit_probe(Xtr, tr_yi, Xte)
            pp_w = fit_probe(Xtr, tr_yp, Xte_wrong)
            results[syntax][name] = {
                "poss_acc": round(float(np.mean(pp == te_yp)), 3),
                "integ_acc": round(float(np.mean(pi == te_yi)), 3),
                "joint_acc": round(float(np.mean((pp == te_yp) & (pi == te_yi))), 3),
                "wrong_entity_poss": round(float(np.mean(pp_w == te_yp)), 3),
            }

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123d Pure-Stream Dual-Space Projected Delta ===")
    for syntax, arm_res in results.items():
        print(f"\n[{syntax}]")
        for name, r in arm_res.items():
            print(
                f"  {name:22s}: poss={r['poss_acc']:.3f} integ={r['integ_acc']:.3f} "
                f"joint={r['joint_acc']:.3f} | wrong_ent={r['wrong_entity_poss']:.3f}"
            )


if __name__ == "__main__":
    main()
