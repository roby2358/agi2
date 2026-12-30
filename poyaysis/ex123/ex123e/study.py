"""ex123e: Contextual Attention-Routed Key Formation for Dual-Space Projected Delta.

Tests 4 routing heads feeding k_bar_t = sum_j alpha_{tj} k_j into Projected Delta Memory:
  1. lag1_adj:         routes to t-1
  2. first_content:    engineered clause-initial content word heuristic
  3. bilinear_W:       s_{tj} = e_t^T W e_j (compiled from disjoint TinyStories)
  4. contextual_head:  s_{tj} = e_t^T W e_j + u^T e_{w_{j-1}} + b_{t-j}
                       trained purely by next-token prediction marginalizing over
                       candidate addresses (no antecedent or verb labels, commas kept)

Across 4 syntactic regimes:
  - adjacent:     "lily found her boat ."
  - separated:    "lily quickly found her boat ."
  - intervening:  "lily near ben found her boat ."
  - fronted_pp:   "near ben , lily found her boat ."
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX123D = Path(__file__).resolve().parent.parent / "ex123d"
EX121 = Path(__file__).resolve().parent.parent.parent / "ex121"
EX117H = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent.parent / "ex117"
for p in (EX123D, EX121, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import segments, words
from fixtures import ACTORS, LONG_FILLER, OBJECTS
from gated_loop import GatedModel, load_model
from kappa_loop import is_content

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


def train_contextual_head(
    model: GatedModel,
    stories: List[List[List[str]]],
    lr: float = 0.05,
    max_stories: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train s_{tj} = e_t^T W e_j + u^T e_{w_{j-1}} + b_{t-j} purely by predicting
    e_t from the attention-weighted mixture sum_j alpha_{tj} e_j (no antecedent labels!).
    """
    dim = model.embedding.shape[1]
    E = model.embedding / np.maximum(np.linalg.norm(model.embedding, axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(123)
    W = rng.normal(0.0, 0.05, size=(dim, dim))
    u = np.zeros(dim, dtype=np.float64)
    b = np.zeros(WIN, dtype=np.float64)

    for story in stories[:max_stories]:
        ids = [model.index[w] for seg in story for w in seg if w in model.index]
        for t in range(2, len(ids)):
            start = max(1, t - WIN)
            js = list(range(start, t))
            et = E[ids[t]]
            Ej = E[ids[start:t]]            # (L, d)
            Ej_prev = E[ids[start - 1 : t - 1]]  # (L, d)
            lags = np.array([t - j - 1 for j in js], dtype=int)

            # Scores using previous token e_{t-1} as query (causal!)
            q = E[ids[t - 1]]
            scores = Ej @ (W.T @ q) + Ej_prev @ u + b[lags]
            alpha = _softmax(scores)
            pred = alpha @ Ej  # (d,)
            # Cosine/MSE loss to predict et from routed key pred
            err = pred - et    # (d,)
            # dL/dalpha_j = err @ Ej[j]
            d_alpha = Ej @ err  # (L,)
            d_scores = alpha * (d_alpha - float(alpha @ d_alpha))

            W -= lr * np.outer(q, d_scores @ Ej)
            u -= lr * (d_scores @ Ej_prev)
            for idx_l, lag in enumerate(lags):
                b[lag] -= lr * d_scores[idx_l]
    return W, u, b


def route_weights(
    model: GatedModel,
    E: np.ndarray,
    toks: List[str],
    ids: List[int],
    t: int,
    head: str,
    W: np.ndarray,
    u: np.ndarray,
    b: np.ndarray,
) -> Tuple[List[int], np.ndarray]:
    start = max(0, t - WIN)
    # Restrict to current sentence (after last '.')
    for j in range(t - 1, start - 1, -1):
        if toks[j] == ".":
            start = j + 1
            break
    if start >= t:
        return [], np.array([])
    js = list(range(start, t))
    if head == "lag1_adj":
        a = np.zeros(len(js))
        a[-1] = 1.0
        return js, a
    if head == "first_content":
        a = np.zeros(len(js))
        for idx_j, j in enumerate(js):
            if is_content(model, toks[j]):
                a[idx_j] = 1.0
                return js, a
        a[0] = 1.0
        return js, a
    # Learned heads
    q = E[ids[t - 1]]
    Ej = E[ids[start:t]]
    lags = np.array([min(WIN - 1, t - j - 1) for j in js], dtype=int)
    if head == "bilinear_W":
        scores = Ej @ (W.T @ q)
    elif head == "contextual_head":
        Ej_prev = np.array([E[ids[j - 1]] if j > 0 else np.zeros(E.shape[1]) for j in js])
        scores = Ej @ (W.T @ q) + Ej_prev @ u + b[lags]
    else:
        raise ValueError(head)
    return js, _softmax(scores)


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


def run_case(model, E, ortho_K, disp4, toks, head, W, u, b, actor_w, verbs_set):
    ids = [model.index[w] for w in toks]
    dim = disp4.shape[1]
    M = np.zeros((dim, dim), dtype=np.float64)
    route_hits = []
    for t in range(1, len(toks)):
        js, alpha = route_weights(model, E, toks, ids, t, head, W, u, b)
        if not len(js):
            continue
        k_bar = alpha @ ortho_K[ids[js[0] : js[-1] + 1]]
        kn = float(np.linalg.norm(k_bar))
        if kn > 1e-8:
            k_bar = k_bar / kn
            v = disp4[ids[t]]
            if np.linalg.norm(v) > 1e-8:
                mk = M @ k_bar
                M += np.outer(v - float(v @ mk) * v, k_bar)
        if toks[t] in verbs_set:
            best_j = js[int(np.argmax(alpha))]
            route_hits.append(1.0 if toks[best_j] == actor_w else 0.0)
    return M @ ortho_K[model.index[actor_w]], (float(np.mean(route_hits)) if route_hits else 0.0)


def build_cases(model, actor_pairs, obj_pairs, syntax: str):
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
                        if syntax == "fronted_pp":
                            return f"near {other} , {actor} {verb} {poss} {obj} ."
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

    print("Training unsupervised contextual routing head on disjoint TinyStories...")
    W, u, b = train_contextual_head(model, stories, max_stories=300)

    tr_actors = [(ACTORS[0], ACTORS[1]), (ACTORS[2], ACTORS[3])]
    te_actors = [(ACTORS[4], ACTORS[5]), (ACTORS[6], ACTORS[7])]
    tr_objs = [(OBJECTS[0], OBJECTS[1]), (OBJECTS[2], OBJECTS[3])]
    te_objs = [(OBJECTS[4], OBJECTS[5]), (OBJECTS[6], OBJECTS[7])]
    verbs_set = {"lost", "found", "broke", "fixed"}

    heads = ("lag1_adj", "first_content", "bilinear_W", "contextual_head")
    results = {}
    for syntax in ("adjacent", "separated", "intervening", "fronted_pp"):
        tr_cases = build_cases(model, tr_actors, tr_objs, syntax)
        te_cases = build_cases(model, te_actors, te_objs, syntax)
        results[syntax] = {}
        for head in heads:
            Xtr = np.array([run_case(model, E, ortho_K, disp4, t, head, W, u, b, a, verbs_set)[0] for t, a, _, _ in tr_cases])
            te_out = [run_case(model, E, ortho_K, disp4, t, head, W, u, b, a, verbs_set) for t, a, _, _ in te_cases]
            Xte = np.array([x for x, _ in te_out])
            r_acc = float(np.mean([r for _, r in te_out]))
            tr_yp = np.array([yp for _, _, yp, _ in tr_cases])
            tr_yi = np.array([yi for _, _, _, yi in tr_cases])
            te_yp = np.array([yp for _, _, yp, _ in te_cases])
            te_yi = np.array([yi for _, _, _, yi in te_cases])
            pp = fit_probe(Xtr, tr_yp, Xte)
            pi = fit_probe(Xtr, tr_yi, Xte)
            results[syntax][head] = {
                "route_acc": round(r_acc, 3),
                "joint_acc": round(float(np.mean((pp == te_yp) & (pi == te_yi))), 3),
            }

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123e Contextual Routing Heads (Route Acc | Joint Acc) ===")
    for syntax, hres in results.items():
        line = " | ".join(f"{h}={hres[h]['route_acc']:.2f}/{hres[h]['joint_acc']:.2f}" for h in heads)
        print(f"  {syntax:12s}: {line}")


if __name__ == "__main__":
    main()
