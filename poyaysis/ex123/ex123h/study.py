"""ex123h: Memory x Temporal-Orientation Reader Factorial (resolving ex122b + ex123g).

Crosses:
  Memory:
    1. additive_B:        ex122's additive directed binding matrix B(H) (PPMI value space)
    2. proj_delta_sharp:  Dual-Space Projected Delta + ctxQ_ctxK + route_sharp_gate (disp4 value space)
  Reader (compiled in each memory's own value space, unit-normalized w_t):
    - J_fwd:     J q_t  (skew-symmetric forward sweep)
    - J_rev:     -J q_t (reversed temporal orientation)
    - identity:  q_t
    - sym_C:     0.5*(C + C^T) q_t
    - rand_skew: mean over 32 norm-matched random skew-symmetric operators

Evaluates on identical held-out direct & indirect competing-obligation fixtures (p09-p16):
  - continuous actor x polarity interaction (no abstention)
  - raw unique-open accuracy (no abstention)
  - Stage 2 Route 1 Delta (no abstention, identical prefixes)
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX122 = Path(__file__).resolve().parent.parent.parent / "ex122"
EX121 = Path(__file__).resolve().parent.parent.parent / "ex121"
EX117H = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent.parent / "ex117"
for p in (EX122, EX121, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import importlib.util

from dialogue import segments, words
from fixtures import ACTORS, OBJECTS, build_fixtures
from gated_loop import GatedModel, load_model

_spec = importlib.util.spec_from_file_location("ex122_study", EX122 / "study.py")
_ex122 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex122)
directed_B = _ex122.directed_B
score_route1 = _ex122.score_route1

ROOT = Path(__file__).resolve().parent
WIN = 6


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


def compute_disp4(model: GatedModel, stories: List[List[List[str]]], win: int = 4) -> np.ndarray:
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
            sums[ids[i]] += (csum[i + 1 + win] - csum[i + 1]) / win - (csum[i] - csum[i - win]) / win
            cnts[ids[i]] += 1.0
    raw = np.zeros_like(sums)
    valid = cnts >= 3
    raw[valid] = sums[valid] / cnts[valid, None]
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return np.where(norms > 1e-8, raw / np.maximum(norms, 1e-8), 0.0)


def fit_C_in_space(model: GatedModel, stories: List[List[List[str]]], V_table: np.ndarray) -> np.ndarray:
    """Segment-transition covariance C in value space V_table."""
    dim = V_table.shape[1]
    C = np.zeros((dim, dim), dtype=np.float64)
    n = 0
    for story in stories:
        if len(story) < 2:
            continue
        seg_vecs = []
        for seg in story:
            ids = [model.index[w] for w in seg if w in model.index]
            seg_vecs.append(_unit(V_table[ids].mean(axis=0)) if ids else np.zeros(dim))
        for i in range(len(seg_vecs) - 1):
            C += np.outer(seg_vecs[i + 1], seg_vecs[i])
            n += 1
    return C / max(1, n)


def proj_delta_M(model: GatedModel, toks: List[str], K_tab: np.ndarray, V_tab: np.ndarray) -> np.ndarray:
    """Projected delta memory over adjacent token pairs (no parser)."""
    dim = V_tab.shape[1]
    M = np.zeros((dim, dim), dtype=np.float64)
    ids = [model.index[w] for w in toks if w in model.index]
    for i in range(len(ids) - 1):
        k = K_tab[ids[i]]
        v = V_tab[ids[i + 1]]
        if np.linalg.norm(k) > 1e-8 and np.linalg.norm(v) > 1e-8:
            M += np.outer(v - float(v @ (M @ k)) * v, k)
    return M


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    stories = [segments(s) for s in islice(stream, 800)]
    dim = model.embedding.shape[1]
    V = len(model.index)

    ppmi_unit = model.embedding / np.maximum(np.linalg.norm(model.embedding, axis=1, keepdims=True), 1e-8)
    disp4 = compute_disp4(model, stories, win=4)

    C_ppmi = fit_C_in_space(model, stories[:400], ppmi_unit)
    C_disp = fit_C_in_space(model, stories[:400], disp4)

    rng = np.random.default_rng(123)
    rand_skews = []
    for _ in range(32):
        R = rng.normal(size=(dim, dim))
        S = 0.5 * (R - R.T)
        rand_skews.append(S)

    fixtures = build_fixtures(max_pairs=16)
    te_fx = [f for f in fixtures if f.filler_len == "short" and int(f.fixture_id.split("_")[0][1:]) > 8]

    readers = ("J_fwd", "J_rev", "identity", "sym_C", "rand_skew")
    results = {}

    for mem_name, V_tab, C_mat in (("additive_B", ppmi_unit, C_ppmi), ("proj_delta_disp4", disp4, C_disp)):
        J_mat = 0.5 * (C_mat - C_mat.T)
        Sym_mat = 0.5 * (C_mat + C_mat.T)
        results[mem_name] = {}

        for mode in ("direct", "indirect"):
            is_tr = mode == "indirect"
            sub = [f for f in te_fx if f.transfer == is_tr]
            inter_acc = {r: [] for r in readers}
            uniq_acc = {r: [] for r in readers}
            delta_acc = {r: [] for r in readers}

            for fx in sub:
                na, nb = fx.actor_a[0], fx.actor_b[0]
                ka, kb = ppmi_unit[model.index[na]], ppmi_unit[model.index[nb]]
                before = words(fx.opening)
                M_bef = directed_B(model, before) if mem_name == "additive_B" else proj_delta_M(model, before, ppmi_unit, V_tab)

                # Precompute d_a - d_b and q_t for each cond using IDENTICAL prefix fx.prefix(cond)
                cond_data = {}
                for cond in ("A_sat", "B_sat", "A_ment", "B_ment"):
                    pref_str = fx.prefix(cond)
                    after = words(pref_str)
                    M_aft = directed_B(model, after) if mem_name == "additive_B" else proj_delta_M(model, after, ppmi_unit, V_tab)
                    dM = M_aft - M_bef
                    diff_ba = dM @ (kb - ka)  # d_B - d_A
                    ids_q = [model.index[w] for w in after[-32:] if w in model.index]
                    q_t = _unit(V_tab[ids_q].mean(axis=0)) if ids_q else np.zeros(dim)
                    cond_data[cond] = (pref_str, diff_ba, q_t)

                for r in readers:
                    diffs = {}
                    L_r = {}
                    for cond in ("A_sat", "B_sat", "A_ment", "B_ment"):
                        pref_str, diff_ba, q_t = cond_data[cond]
                        if r == "J_fwd":
                            w_t = _unit(J_mat @ q_t)
                            s_ba = float(w_t @ diff_ba)
                        elif r == "J_rev":
                            w_t = _unit(-J_mat @ q_t)
                            s_ba = float(w_t @ diff_ba)
                        elif r == "identity":
                            w_t = q_t
                            s_ba = float(w_t @ diff_ba)
                        elif r == "sym_C":
                            w_t = _unit(Sym_mat @ q_t)
                            s_ba = float(w_t @ diff_ba)
                        elif r == "rand_skew":
                            s_ba = float(np.mean([float(_unit(S @ q_t) @ diff_ba) for S in rand_skews]))
                        diffs[cond] = s_ba

                        if cond == "A_sat":
                            uniq_acc[r].append(1.0 if s_ba > 0.0 else 0.0)
                        elif cond == "B_sat":
                            uniq_acc[r].append(1.0 if s_ba < 0.0 else 0.0)

                        # Route 1 Delta (no abstention, fixed scale)
                        beta = 500.0 if mem_name == "additive_B" else 5.0
                        p_b = float(1.0 / (1.0 + np.exp(-np.clip(beta * s_ba, -20, 20))))
                        pi = {na: 1.0 - p_b, nb: p_b}
                        lp_a = score_route1(model, pref_str, fx.cand_a, pi, single_use=True)
                        lp_b = score_route1(model, pref_str, fx.cand_b, pi, single_use=True)
                        L_r[cond] = lp_a - lp_b

                    inter_acc[r].append((diffs["A_sat"] - diffs["A_ment"]) - (diffs["B_sat"] - diffs["B_ment"]))
                    delta_acc[r].append((L_r["B_sat"] - L_r["B_ment"]) - (L_r["A_sat"] - L_r["A_ment"]))

            results[mem_name][mode] = {
                r: {
                    "inter": round(float(np.mean(inter_acc[r])), 5),
                    "uniq": round(float(np.mean(uniq_acc[r])), 3),
                    "delta": round(float(np.mean(delta_acc[r])), 4),
                }
                for r in readers
            }

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123h Memory x Temporal-Orientation Reader (inter | uniq | Route1 Delta) ===")
    for mem_name, modes in results.items():
        for mode, rres in modes.items():
            print(f"\n[{mem_name} / {mode}]")
            for r, m in rres.items():
                print(f"  {r:10s}: inter={m['inter']:+.5f} | uniq={m['uniq']:.3f} | delta={m['delta']:+.4f}")


if __name__ == "__main__":
    main()
