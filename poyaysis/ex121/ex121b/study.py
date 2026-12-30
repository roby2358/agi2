"""ex121b: Representation diagnostic — Is consequential state change recoverable?

Freezes the ex117h GatedModel (no new retention training) and tests whether an
incoming event produces a binding-specific, polarity-carrying state change across
four representations:
  1. scene_diff:  M(H u_t) - M(H)
  2. bind_diff:   directed 2nd-order binding shift B(H u_t) e_actor - B(H) e_actor
  3. occ_diff:    2-token occurrence-read shift on (obj_a, obj_b)
  4. pred_diff:   D26 predictive-state shift r_{H u_t}(b) - r_H(b)

Crosses Polarity (satisfied vs mentioned) x Ownership (A vs B) x Transfer
(direct vs indirect) x Delay (immediate vs delayed), evaluated with held-out
linear probes on disjoint actor-object families and shuffled-binding controls.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX121 = Path(__file__).resolve().parent.parent
EX117H = EX121.parent / "ex117" / "ex117h"
EX117E = EX121.parent / "ex117" / "ex117e"
EX117A = EX121.parent / "ex117" / "ex117a"
EX117 = EX121.parent / "ex117"
for p in (EX121, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import START, words
from fixtures import LONG_FILLER, build_fixtures
from gated_loop import GatedModel, load_model

ROOT = Path(__file__).resolve().parent
REPS = ("scene_diff", "bind_diff", "occ_diff", "pred_diff")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def _directed_binding_read(model: GatedModel, toks: List[str], actor: str) -> np.ndarray:
    """2nd-order directed local binding matrix B(H) queried by actor embedding."""
    dim = model.embedding.shape[1]
    if actor not in model.index:
        return np.zeros(dim)
    valid = [model.index[w] for w in toks if w in model.index]
    if len(valid) < 2:
        return np.zeros(dim)
    B = np.zeros((dim, dim), dtype=np.float64)
    for i in range(len(valid) - 1):
        u = model.embedding[valid[i]]
        v = model.embedding[valid[i + 1]]
        B += np.outer(v, u)
    B /= max(1, len(valid) - 1)
    q = _unit(model.embedding[model.index[actor]])
    return B @ q


def _occ_read_vec(toks: List[str], actor: str, obj_a: str, obj_b: str) -> np.ndarray:
    """2-token occurrence-read counts following '<actor> <verb>' for obj_a, obj_b, and match count."""
    c_a, c_b, c_any = 0.0, 0.0, 0.0
    for i in range(len(toks) - 2):
        if toks[i] == actor:
            nxt = toks[i + 2]
            c_any += 1.0
            if nxt == obj_a:
                c_a += 1.0
            elif nxt == obj_b:
                c_b += 1.0
    denom = max(1.0, c_any)
    return np.array([c_a / denom, c_b / denom, (c_a - c_b) / denom, c_any / 10.0], dtype=np.float64)


def _pred_state_vec(model: GatedModel, toks: List[str], query_toks: List[str]) -> np.ndarray:
    """D26 predictive-state expectation: E_{w ~ P_base(. | H, q_b)}[e_w]."""
    full = toks + query_toks
    row_ctx = [START, START] + full
    key = tuple(row_ctx[-2:])
    used_key = key if key in model.banks else key[-1:]
    terms, keys, bias, ids = model.banks[used_key]
    query = model.observe(full[-32:])
    sp = model.stream.prediction(full[-64:])
    logits = keys @ (4 * query) + bias + 3 * (model.bridge.dest[ids] @ sp)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return probs @ keys  # 64-dim expected next-token embedding


def extract_features(
    model: GatedModel,
    before_toks: List[str],
    after_toks: List[str],
    actor: str,
    obj_a: str,
    obj_b: str,
) -> Dict[str, np.ndarray]:
    """Extract the 4 state-difference representations for binding (actor, obj)."""
    q_b = [actor, "had"]
    return {
        "scene_diff": model.observe(after_toks[-32:]) - model.observe(before_toks[-32:]),
        "bind_diff": _directed_binding_read(model, after_toks, actor)
        - _directed_binding_read(model, before_toks, actor),
        "occ_diff": _occ_read_vec(after_toks, actor, obj_a, obj_b)
        - _occ_read_vec(before_toks, actor, obj_a, obj_b),
        "pred_diff": _pred_state_vec(model, after_toks, q_b)
        - _pred_state_vec(model, before_toks, q_b),
    }


def fit_and_eval_linear_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    l2: float = 1.0,
) -> float:
    """Closed-form ridge classifier (fast, deterministic, zero-hyperparameter-fishing)."""
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-6
    Xtr = (X_train - mean) / std
    Xte = (X_test - mean) / std
    # Add bias column
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    ytr_pm = 2.0 * y_train - 1.0
    reg = l2 * np.eye(Xtr.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ ytr_pm)
    preds = (Xte @ w > 0.0).astype(np.float64)
    return float(np.mean(preds == y_test))


def run_diagnostic(model: GatedModel) -> Dict:
    fixtures = build_fixtures(max_pairs=16)  # 16 actor-object pairs (p01..p16)
    # Disjoint family split: p01..p08 train, p09..p16 test (zero shared actor-object pairs)
    rng_shuf = np.random.default_rng(121)

    results = {}
    for delay in ("immediate", "delayed"):
        for transfer_mode in ("direct", "indirect"):
            is_transfer = transfer_mode == "indirect"
            sub_fx = [f for f in fixtures if f.transfer == is_transfer and f.filler_len == "short"]

            # Build records for Polarity (sat=1 vs ment=0 on affected binding A)
            # and Ownership (A_sat=1 vs B_sat=0 queried on binding A)
            data = {
                task: {rep: {"tr_X": [], "tr_y": [], "te_X": [], "te_y": [], "shuf_X": []} for rep in REPS}
                for task in ("polarity", "ownership")
            }

            # Pre-collect actors for shuffled-binding control
            all_actors = [f.actor_a[0] for f in sub_fx]
            shuf_idx = rng_shuf.permutation(len(sub_fx))

            for fi, fx in enumerate(sub_fx):
                pair_num = int(fx.fixture_id.split("_")[0][1:])
                is_train = pair_num <= 8
                before_toks = words(fx.opening)
                filler_toks = words(LONG_FILLER) if delay == "delayed" else []
                shuf_actor = all_actors[shuf_idx[fi]]

                # 1. Polarity: A_sat (y=1) vs A_ment (y=0), queried on actor_a
                for cond, label in (("A_sat", 1.0), ("A_ment", 0.0)):
                    after_toks = before_toks + words(fx.events[cond]) + filler_toks
                    feats = extract_features(model, before_toks, after_toks, fx.actor_a[0], fx.obj_a, fx.obj_b)
                    s_feats = extract_features(model, before_toks, after_toks, shuf_actor, fx.obj_a, fx.obj_b)
                    for rep in REPS:
                        bucket = data["polarity"][rep]
                        if is_train:
                            bucket["tr_X"].append(feats[rep])
                            bucket["tr_y"].append(label)
                        else:
                            bucket["te_X"].append(feats[rep])
                            bucket["te_y"].append(label)
                            bucket["shuf_X"].append(s_feats[rep])

                # 2. Ownership: A_sat (y=1) vs B_sat (y=0), queried on actor_a
                for cond, label in (("A_sat", 1.0), ("B_sat", 0.0)):
                    after_toks = before_toks + words(fx.events[cond]) + filler_toks
                    feats = extract_features(model, before_toks, after_toks, fx.actor_a[0], fx.obj_a, fx.obj_b)
                    s_feats = extract_features(model, before_toks, after_toks, shuf_actor, fx.obj_a, fx.obj_b)
                    for rep in REPS:
                        bucket = data["ownership"][rep]
                        if is_train:
                            bucket["tr_X"].append(feats[rep])
                            bucket["tr_y"].append(label)
                        else:
                            bucket["te_X"].append(feats[rep])
                            bucket["te_y"].append(label)
                            bucket["shuf_X"].append(s_feats[rep])

            key = f"{delay}_{transfer_mode}"
            results[key] = {}
            for task in ("polarity", "ownership"):
                results[key][task] = {}
                for rep in REPS:
                    b = data[task][rep]
                    acc = fit_and_eval_linear_probe(
                        np.array(b["tr_X"]), np.array(b["tr_y"]), np.array(b["te_X"]), np.array(b["te_y"])
                    )
                    shuf_acc = fit_and_eval_linear_probe(
                        np.array(b["tr_X"]), np.array(b["tr_y"]), np.array(b["shuf_X"]), np.array(b["te_y"])
                    )
                    results[key][task][rep] = {
                        "heldout_acc": round(acc, 4),
                        "shuffled_binding_acc": round(shuf_acc, 4),
                        "binding_specificity": round(acc - shuf_acc, 4),
                    }
    return results


def main():
    print("Loading frozen ex117h GatedModel...")
    model, _ = load_model()
    results = run_diagnostic(model)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== ex121b Representation Diagnostic (Held-out Acc | Shuffled-Binding Acc | Specificity) ===")
    for cond_key, tasks in results.items():
        print(f"\n[{cond_key}]")
        for task, reps in tasks.items():
            row = "  " + f"{task:10s}: "
            parts = []
            for rep in REPS:
                r = reps[rep]
                parts.append(f"{rep}={r['heldout_acc']:.3f}({r['binding_specificity']:+.3f})")
            print(row + " | ".join(parts))


if __name__ == "__main__":
    main()
