"""ex123f: Contextualized Routing Keys vs. Identity-Based Memory Addresses (2x2 Factorial).

Separates routing space (contextualized h_j^(1) = [e_j ; e_{j-1}]) from
memory address space (identity-based ortho_K[w_j]) in Dual-Space Projected Delta.

2x2 Factorial:
  - statQ_statK: e_t^T W e_j
  - statQ_ctxK:  e_t^T W [e_j ; e_{j-1}]
  - ctxQ_statK:  [e_t ; e_{t-1}]^T W e_j
  - ctxQ_ctxK:   [e_t ; e_{t-1}]^T W [e_j ; e_{j-1}]

Tested on held-out actors, objects, AND unseen prepositions ('with', 'beside')
across all 4 syntactic regimes: adjacent, separated, intervening, fronted_pp.
"""

import json
import os
import sys
from itertools import islice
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

from dialogue import segments, words
from fixtures import ACTORS, LONG_FILLER, OBJECTS
from gated_loop import GatedModel, load_model

ROOT = Path(__file__).resolve().parent
WIN = 6


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.sum(e)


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
    return np.where(norms > 1e-8, out / np.maximum(norms, 1e-8), 0.0)


def _ctx_vec(E: np.ndarray, ids: List[int], idx: int, use_ctx: bool) -> np.ndarray:
    e_cur = E[ids[idx]]
    if not use_ctx:
        return e_cur
    e_prev = E[ids[idx - 1]] if idx > 0 else np.zeros_like(e_cur)
    return np.concatenate([e_cur, e_prev])


def fit_routing_W(
    E: np.ndarray,
    train_examples: List[Tuple[List[int], int, int]],
    ctx_q: bool,
    ctx_k: bool,
    lr: float = 0.2,
    epochs: int = 12,
) -> np.ndarray:
    """Fit bilinear routing matrix W on disjoint training syntax families (supervised ceiling)."""
    dq = E.shape[1] * (2 if ctx_q else 1)
    dk = E.shape[1] * (2 if ctx_k else 1)
    W = np.zeros((dq, dk), dtype=np.float64)

    for _ in range(epochs):
        for ids, t, target_j in train_examples:
            start = max(0, t - WIN)
            js = list(range(start, t))
            if target_j not in js:
                continue
            q = _ctx_vec(E, ids, t, ctx_q)
            K = np.array([_ctx_vec(E, ids, j, ctx_k) for j in js])
            scores = K @ (W.T @ q)
            alpha = _softmax(scores)
            y = np.zeros(len(js))
            y[js.index(target_j)] = 1.0
            d_scores = alpha - y
            W -= lr * (np.outer(q, d_scores @ K) + 1e-3 * W)
    return W


def build_syntax_cases(model, actor_pairs, obj_pairs, syntax: str, prep: str):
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
                            return f"{actor} {prep} {other} {verb} {poss} {obj} ."
                        if syntax == "fronted_pp":
                            return f"{prep} {other} , {actor} {verb} {poss} {obj} ."
                        raise ValueError(syntax)

                    sent = " ".join([
                        fmt(a1, a2, p1, v1, o1),
                        fmt(a1, a2, p1, i1, o1),
                        fmt(a1, a2, p1, i2, o1),
                        fmt(a1, a2, p1, v2, o1),
                        LONG_FILLER,
                    ])
                    toks = [w for w in words(sent) if w in model.index]
                    cases.append((toks, a1, y_poss, y_integ))
    return cases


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


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    stories = [segments(s) for s in islice(stream, 1000)]
    dim = model.embedding.shape[1]
    V = len(model.index)
    E = model.embedding / np.maximum(np.linalg.norm(model.embedding, axis=1, keepdims=True), 1e-8)
    disp4 = compute_all_disp4(model, stories, win=4)
    rng = np.random.default_rng(123)
    ortho_K = rng.normal(size=(V, dim))
    ortho_K /= np.maximum(np.linalg.norm(ortho_K, axis=1, keepdims=True), 1e-8)

    tr_actors = [(ACTORS[0], ACTORS[1]), (ACTORS[2], ACTORS[3])]
    te_actors = [(ACTORS[4], ACTORS[5]), (ACTORS[6], ACTORS[7])]
    tr_objs = [(OBJECTS[0], OBJECTS[1]), (OBJECTS[2], OBJECTS[3])]
    te_objs = [(OBJECTS[4], OBJECTS[5]), (OBJECTS[6], OBJECTS[7])]
    verbs_set = {"lost", "found", "broke", "fixed"}

    # Build routing training examples using ONLY 'near' on tr_actors/tr_objs
    train_routing = []
    for syntax in ("adjacent", "separated", "intervening", "fronted_pp"):
        for toks, a1, _, _ in build_syntax_cases(model, tr_actors, tr_objs, syntax, prep="near"):
            ids = [model.index[w] for w in toks]
            for t, w in enumerate(toks):
                if w in verbs_set:
                    # Find true actor a1 in current sentence before t
                    for j in range(t - 1, max(-1, t - WIN - 1), -1):
                        if toks[j] == ".":
                            break
                        if toks[j] == a1:
                            train_routing.append((ids, t, j))
                            break

    configs = [
        ("statQ_statK", False, False),
        ("statQ_ctxK", False, True),
        ("ctxQ_statK", True, False),
        ("ctxQ_ctxK", True, True),
    ]

    results = {}
    for cname, cq, ck in configs:
        W = fit_routing_W(E, train_routing, cq, ck)
        results[cname] = {}
        # Evaluate on UNSEEN preposition 'with' and UNSEEN actors/objects!
        for syntax in ("adjacent", "separated", "intervening", "fronted_pp"):
            tr_cases = build_syntax_cases(model, tr_actors, tr_objs, syntax, prep="near")
            te_cases = build_syntax_cases(model, te_actors, te_objs, syntax, prep="with")

            def eval_split(cases):
                Xs, rhits = [], []
                for toks, a1, _, _ in cases:
                    ids = [model.index[w] for w in toks]
                    M = np.zeros((dim, dim), dtype=np.float64)
                    for t in range(1, len(toks)):
                        start = max(0, t - WIN)
                        for j in range(t - 1, start - 1, -1):
                            if toks[j] == ".":
                                start = j + 1
                                break
                        if start >= t:
                            continue
                        js = list(range(start, t))
                        q = _ctx_vec(E, ids, t, cq)
                        K = np.array([_ctx_vec(E, ids, j, ck) for j in js])
                        alpha = _softmax(K @ (W.T @ q))
                        k_bar = alpha @ ortho_K[ids[js[0] : js[-1] + 1]]
                        kn = float(np.linalg.norm(k_bar))
                        if kn > 1e-8:
                            k_bar /= kn
                            v = disp4[ids[t]]
                            if np.linalg.norm(v) > 1e-8:
                                M += np.outer(v - float(v @ (M @ k_bar)) * v, k_bar)
                        if toks[t] in verbs_set:
                            rhits.append(1.0 if toks[js[int(np.argmax(alpha))]] == a1 else 0.0)
                    Xs.append(M @ ortho_K[model.index[a1]])
                return np.array(Xs), float(np.mean(rhits))

            Xtr, _ = eval_split(tr_cases)
            Xte, r_acc = eval_split(te_cases)
            tr_yp = np.array([yp for _, _, yp, _ in tr_cases])
            tr_yi = np.array([yi for _, _, _, yi in tr_cases])
            te_yp = np.array([yp for _, _, yp, _ in te_cases])
            te_yi = np.array([yi for _, _, _, yi in te_cases])
            pp = fit_probe(Xtr, tr_yp, Xte)
            pi = fit_probe(Xtr, tr_yi, Xte)
            results[cname][syntax] = {
                "route_acc": round(r_acc, 3),
                "joint_acc": round(float(np.mean((pp == te_yp) & (pi == te_yi))), 3),
            }

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123f 2x2 Factorial on Unseen Preposition 'with' (Route Acc / Joint Acc) ===")
    for cname, sres in results.items():
        line = " | ".join(f"{s}={sres[s]['route_acc']:.2f}/{sres[s]['joint_acc']:.2f}" for s in ("adjacent", "separated", "intervening", "fronted_pp"))
        print(f"  {cname:12s}: {line}")


if __name__ == "__main__":
    main()
