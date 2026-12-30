"""ex123a: Keyed Delta-Rule Overwrite vs. Additive & Decay Associative Memory.

Two tracks:
  1. Stream track (no parser): every adjacent pair writes k = unit(e_{w_t}), v = e_{w_{t+1}}
  2. Clause track (engineered addressing): writes actor -> verb or (actor*obj) -> verb

Across 4 interference regimes on order-reversal counterfactuals (lost/found vs found/lost):
  1. order_only:       clean order reversal + neutral filler
  2. foreign_key:      Ben acts repeatedly (foreign actor interference)
  3. same_actor_diff_obj: Lily loses her kite after finding/losing her boat
  4. same_key_neutral: Lily admired her boat (critical negative control for last-write-wins)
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

from dialogue import words
from fixtures import ACTORS, LONG_FILLER, OBJECTS
from gated_loop import GatedModel, load_model

ROOT = Path(__file__).resolve().parent


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def _mem_update(M: np.ndarray, k: np.ndarray, v: np.ndarray, rule: str, lam: float = 0.92) -> np.ndarray:
    if rule == "additive":
        return M + np.outer(v, k)
    if rule == "decay":
        return lam * M + np.outer(v, k)
    if rule == "delta":
        return M + np.outer(v - M @ k, k)
    raise ValueError(rule)


def run_stream(model: GatedModel, toks: List[str], actor: str, rule: str) -> np.ndarray:
    dim = model.embedding.shape[1]
    M = np.zeros((dim, dim), dtype=np.float64)
    valid = [model.index[w] for w in toks if w in model.index]
    for i in range(len(valid) - 1):
        k = _unit(model.embedding[valid[i]])
        v = model.embedding[valid[i + 1]]
        M = _mem_update(M, k, v, rule)
    q = _unit(model.embedding[model.index[actor]])
    return M @ q


def run_clause(
    model: GatedModel,
    clauses: List[Tuple[str, str, str]],
    query_actor: str,
    query_obj: str,
    rule: str,
    key_mode: str,
    ortho_map: Dict,
) -> np.ndarray:
    dim = model.embedding.shape[1]
    M = np.zeros((dim, dim), dtype=np.float64)
    for actor, verb, obj in clauses:
        if key_mode == "dense_actor":
            k = _unit(model.embedding[model.index[actor]])
        elif key_mode == "dense_comp":
            k = _unit(model.embedding[model.index[actor]] * model.embedding[model.index[obj]])
        elif key_mode == "ortho_actor":
            k = ortho_map[actor]
        elif key_mode == "ortho_comp":
            k = ortho_map[(actor, obj)]
        else:
            raise ValueError(key_mode)
        v = model.embedding[model.index[verb]]
        M = _mem_update(M, k, v, rule)

    if key_mode == "dense_actor":
        q = _unit(model.embedding[model.index[query_actor]])
    elif key_mode == "dense_comp":
        q = _unit(model.embedding[model.index[query_actor]] * model.embedding[model.index[query_obj]])
    elif key_mode == "ortho_actor":
        q = ortho_map[query_actor]
    else:
        q = ortho_map[(query_actor, query_obj)]
    return M @ q


def fit_probe(Xtr, ytr, Xte, yte, l2=1.0) -> float:
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr_n = np.hstack([(Xtr - mean) / std, np.ones((len(Xtr), 1))])
    Xte_n = np.hstack([(Xte - mean) / std, np.ones((len(Xte), 1))])
    y_pm = 2.0 * ytr - 1.0
    reg = l2 * np.eye(Xtr_n.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xtr_n.T @ Xtr_n + reg, Xtr_n.T @ y_pm)
    return float(np.mean((Xte_n @ w > 0.0) == yte))


def build_cases(actors, objs, regime: str):
    cases = []
    for ai, (actor, _, poss) in enumerate(actors):
        other_actor, _, other_poss = ACTORS[(ai + 1) % len(ACTORS)]
        for oi, obj in enumerate(objs):
            other_obj = OBJECTS[(oi + 1) % len(OBJECTS)]
            for y, (v1, v2) in ((1.0, ("lost", "found")), (0.0, ("found", "lost"))):
                clauses = [(actor, v1, obj), (actor, v2, obj)]
                sent = f"{actor} {v1} {poss} {obj} . {actor} {v2} {poss} {obj} ."
                if regime == "order_only":
                    sent += f" {LONG_FILLER}"
                elif regime == "foreign_key":
                    clauses.extend([(other_actor, "lost", other_obj), (other_actor, "found", other_obj)])
                    sent += f" {other_actor} lost {other_poss} {other_obj} . {other_actor} found {other_poss} {other_obj} . {LONG_FILLER}"
                elif regime == "same_actor_diff_obj":
                    clauses.append((actor, "lost", other_obj))
                    sent += f" {actor} lost {poss} {other_obj} . {LONG_FILLER}"
                elif regime == "same_key_neutral":
                    clauses.append((actor, "liked", obj))
                    sent += f" {actor} liked {poss} {obj} . {LONG_FILLER}"
                cases.append((words(sent), clauses, actor, obj, y))
    return cases


def main():
    print("Loading frozen ex117h GatedModel...")
    model, _ = load_model()
    dim = model.embedding.shape[1]

    # Orthogonal key table (disjoint unit basis vectors for actors and actor-object pairs)
    rng = np.random.default_rng(123)
    Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    ortho_map = {}
    idx = 0
    for a, _, _ in ACTORS:
        ortho_map[a] = Q[:, idx]
        idx += 1
    for a, _, _ in ACTORS:
        for o in OBJECTS:
            ortho_map[(a, o)] = Q[:, idx % dim]
            idx += 1

    tr_actors, te_actors = ACTORS[:4], ACTORS[4:]
    tr_objs, te_objs = OBJECTS[:4], OBJECTS[4:]

    configs = [
        ("stream_additive", "stream", "additive", None),
        ("stream_decay", "stream", "decay", None),
        ("stream_delta", "stream", "delta", None),
        ("clause_dense_actor_delta", "clause", "delta", "dense_actor"),
        ("clause_dense_comp_delta", "clause", "delta", "dense_comp"),
        ("clause_ortho_actor_delta", "clause", "delta", "ortho_actor"),
        ("clause_ortho_comp_delta", "clause", "delta", "ortho_comp"),
    ]

    regimes = ("order_only", "foreign_key", "same_actor_diff_obj", "same_key_neutral")
    results = {}

    for regime in regimes:
        tr_cases = build_cases(tr_actors, tr_objs, regime)
        te_cases = build_cases(te_actors, te_objs, regime)
        results[regime] = {}
        for name, track, rule, kmode in configs:
            if track == "stream":
                Xtr = np.array([run_stream(model, t, a, rule) for t, _, a, _, _ in tr_cases])
                Xte = np.array([run_stream(model, t, a, rule) for t, _, a, _, _ in te_cases])
            else:
                Xtr = np.array([run_clause(model, cl, a, o, rule, kmode, ortho_map) for _, cl, a, o, _ in tr_cases])
                Xte = np.array([run_clause(model, cl, a, o, rule, kmode, ortho_map) for _, cl, a, o, _ in te_cases])
            ytr = np.array([y for _, _, _, _, y in tr_cases])
            yte = np.array([y for _, _, _, _, y in te_cases])
            results[regime][name] = round(fit_probe(Xtr, ytr, Xte, yte), 4)

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123a Delta-Rule Selective Persistence (Held-out Acc) ===")
    for regime, accs in results.items():
        print(f"\n[{regime}]")
        for name, acc in accs.items():
            print(f"  {name:26s}: {acc:.3f}")


if __name__ == "__main__":
    main()
