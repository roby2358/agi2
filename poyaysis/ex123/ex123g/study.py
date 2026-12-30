"""ex123g: Write-Permission Gating (gamma_t) for Projected Delta Memory.

Uses ex123f's ctxQ_ctxK routing head (1.00 routing across all 4 syntactic regimes
on unseen preposition 'with') and compares 6 write-permission gates:
  1. all_write:          gamma_t = 1 on all tokens
  2. disp_norm_gate:     gamma_t = 1 if ||v_t^raw|| >= vocab_75th_pct else 0
  3. route_sharp_gate:   gamma_t = 1 if 1 - H(alpha_t)/log(L) >= 0.50 else 0
  4. random_matched:     random gate matched to disp_norm stream write rate
  5. oracle_verb_soft:   gamma_t = 1 on predicates, unit-normalized soft k_bar_t
  6. oracle_verb_hard:   gamma_t = 1 on predicates, hard argmax k_{j*}
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX123F = Path(__file__).resolve().parent.parent / "ex123f"
EX121 = Path(__file__).resolve().parent.parent.parent / "ex121"
EX117H = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent.parent / "ex117"
for p in (EX123F, EX121, EX117H, EX117E, EX117A, EX117):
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


def compute_disp4_and_norms(model: GatedModel, stories: List[List[List[str]]], win: int = 4):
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
    raw = np.zeros_like(sums)
    valid = cnts >= 3
    raw[valid] = sums[valid] / cnts[valid, None]
    norms = np.linalg.norm(raw, axis=1)
    unit = np.where(norms[:, None] > 1e-8, raw / np.maximum(norms[:, None], 1e-8), 0.0)
    return unit, norms, valid


def _ctx_vec(E: np.ndarray, ids: List[int], idx: int) -> np.ndarray:
    e_cur = E[ids[idx]]
    e_prev = E[ids[idx - 1]] if idx > 0 else np.zeros_like(e_cur)
    return np.concatenate([e_cur, e_prev])


def fit_routing_W(E: np.ndarray, train_examples: List[Tuple[List[int], int, int]], lr=0.2, epochs=12) -> np.ndarray:
    d = E.shape[1] * 2
    W = np.zeros((d, d), dtype=np.float64)
    for _ in range(epochs):
        for ids, t, target_j in train_examples:
            start = max(0, t - WIN)
            js = list(range(start, t))
            if target_j not in js:
                continue
            q = _ctx_vec(E, ids, t)
            K = np.array([_ctx_vec(E, ids, j) for j in js])
            alpha = _softmax(K @ (W.T @ q))
            y = np.zeros(len(js))
            y[js.index(target_j)] = 1.0
            W -= lr * (np.outer(q, (alpha - y) @ K) + 1e-3 * W)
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
    disp4, disp_norms, valid_mask = compute_disp4_and_norms(model, stories, win=4)
    disp_thresh = float(np.quantile(disp_norms[valid_mask], 0.75))

    rng = np.random.default_rng(123)
    ortho_K = rng.normal(size=(V, dim))
    ortho_K /= np.maximum(np.linalg.norm(ortho_K, axis=1, keepdims=True), 1e-8)

    tr_actors = [(ACTORS[0], ACTORS[1]), (ACTORS[2], ACTORS[3])]
    te_actors = [(ACTORS[4], ACTORS[5]), (ACTORS[6], ACTORS[7])]
    tr_objs = [(OBJECTS[0], OBJECTS[1]), (OBJECTS[2], OBJECTS[3])]
    te_objs = [(OBJECTS[4], OBJECTS[5]), (OBJECTS[6], OBJECTS[7])]
    verbs_set = {"lost", "found", "broke", "fixed"}

    train_routing = []
    for syntax in ("adjacent", "separated", "intervening", "fronted_pp"):
        for toks, a1, _, _ in build_syntax_cases(model, tr_actors, tr_objs, syntax, prep="near"):
            ids = [model.index[w] for w in toks]
            for t, w in enumerate(toks):
                if w in verbs_set:
                    for j in range(t - 1, max(-1, t - WIN - 1), -1):
                        if toks[j] == ".":
                            break
                        if toks[j] == a1:
                            train_routing.append((ids, t, j))
                            break
    W = fit_routing_W(E, train_routing)

    gates = ("all_write", "disp_norm_gate", "route_sharp_gate", "random_matched", "oracle_verb_soft", "oracle_verb_hard")
    results = {}

    for gate in gates:
        results[gate] = {}
        for syntax in ("adjacent", "separated", "intervening", "fronted_pp"):
            tr_cases = build_syntax_cases(model, tr_actors, tr_objs, syntax, prep="near")
            te_cases = build_syntax_cases(model, te_actors, te_objs, syntax, prep="with")
            g_rng = np.random.default_rng(123)

            def eval_split(cases):
                Xs = []
                n_writes, n_toks = 0, 0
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
                        n_toks += 1
                        js = list(range(start, t))
                        q = _ctx_vec(E, ids, t)
                        K = np.array([_ctx_vec(E, ids, j) for j in js])
                        alpha = _softmax(K @ (W.T @ q))
                        ent = float(-np.sum(alpha * np.log(np.clip(alpha, 1e-12, 1.0))))
                        sharp = 1.0 - ent / float(np.log(max(2, len(js))))

                        if gate == "all_write":
                            gamma = 1.0
                        elif gate == "disp_norm_gate":
                            gamma = 1.0 if disp_norms[ids[t]] >= disp_thresh else 0.0
                        elif gate == "route_sharp_gate":
                            gamma = 1.0 if sharp >= 0.50 else 0.0
                        elif gate == "random_matched":
                            gamma = 1.0 if g_rng.random() < 0.25 else 0.0
                        elif gate in ("oracle_verb_soft", "oracle_verb_hard"):
                            gamma = 1.0 if toks[t] in verbs_set else 0.0

                        if gamma > 0.0:
                            n_writes += 1
                            if gate == "oracle_verb_hard":
                                k_bar = ortho_K[ids[js[int(np.argmax(alpha))]]]
                            else:
                                k_bar = alpha @ ortho_K[ids[js[0] : js[-1] + 1]]
                                kn = float(np.linalg.norm(k_bar))
                                k_bar = k_bar / kn if kn > 1e-8 else np.zeros(dim)
                            v = disp4[ids[t]]
                            if np.linalg.norm(k_bar) > 1e-8 and np.linalg.norm(v) > 1e-8:
                                M += gamma * np.outer(v - float(v @ (M @ k_bar)) * v, k_bar)
                    Xs.append(M @ ortho_K[model.index[a1]])
                return np.array(Xs), n_writes / max(1, n_toks)

            Xtr, _ = eval_split(tr_cases)
            Xte, wrate = eval_split(te_cases)
            tr_yp = np.array([yp for _, _, yp, _ in tr_cases])
            tr_yi = np.array([yi for _, _, _, yi in tr_cases])
            te_yp = np.array([yp for _, _, yp, _ in te_cases])
            te_yi = np.array([yi for _, _, _, yi in te_cases])
            pp = fit_probe(Xtr, tr_yp, Xte)
            pi = fit_probe(Xtr, tr_yi, Xte)
            results[gate][syntax] = {
                "write_rate": round(wrate, 3),
                "joint_acc": round(float(np.mean((pp == te_yp) & (pi == te_yi))), 3),
            }

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123g Write-Permission Gating (WriteRate / JointAcc on Unseen 'with') ===")
    for gate, sres in results.items():
        line = " | ".join(f"{s}={sres[s]['write_rate']:.2f}/{sres[s]['joint_acc']:.2f}" for s in ("adjacent", "separated", "intervening", "fronted_pp"))
        print(f"  {gate:18s}: {line}")


if __name__ == "__main__":
    main()
