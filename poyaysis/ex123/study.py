"""ex123: Does corpus-compiled noncommuting composition recover final state?

Tests whether compiling each word w as a rank-4 ridge displacement operator
  A_w = E[(h_after - h_before) h_before^T | w] (E[h_before h_before^T | w] + l2 I)^-1
acting on state s_{t+1} = normalize((I + alpha * A_w) s_t)
recovers final state on order-reversal counterfactuals with identical vocabulary:
  "Lily lost her boat. Lily found her boat."  vs
  "Lily found her boat. Lily lost her boat."

Arms:
  1. additive_M:      commutative scene pooling M(H)
  2. directed_B:      2nd-order directed binding matrix B(H) e_actor
  3. diag_commuting:  shared-basis diagonal commuting operators (rank-4, matched norm)
  4. rand_noncomm:    random noncommuting rank-4 operators (matched norm)
  5. shuf_compiled:   compiled A_w permuted among frequency-matched words
  6. compiled_Aw:     corpus-compiled rank-4 displacement operators A_w
  7. last_pred_only:  recency baseline (embedding of last predicate only)
"""

import json
import os
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

EX121 = Path(__file__).resolve().parent.parent / "ex121"
EX117H = Path(__file__).resolve().parent.parent / "ex117" / "ex117h"
EX117E = Path(__file__).resolve().parent.parent / "ex117" / "ex117e"
EX117A = Path(__file__).resolve().parent.parent / "ex117" / "ex117a"
EX117 = Path(__file__).resolve().parent.parent / "ex117"
for p in (EX121, EX117H, EX117E, EX117A, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dialogue import segments, words
from fixtures import ACTORS, LONG_FILLER, OBJECTS, SHORT_FILLER
from gated_loop import GatedModel, load_model

ROOT = Path(__file__).resolve().parent
ARMS = (
    "additive_M",
    "directed_B",
    "diag_commuting",
    "rand_noncomm",
    "shuf_compiled",
    "compiled_Aw",
    "last_pred_only",
)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.zeros_like(v)


def compile_word_operators(
    model: GatedModel,
    stories: List[List[List[str]]],
    target_words: List[str],
    rank: int = 4,
    l2: float = 1.0,
    win: int = 4,
) -> Dict[str, np.ndarray]:
    """Compile rank-r ridge displacement operators A_w from disjoint TinyStories.
    Focal token w is excluded from both h_before and h_after.
    """
    dim = model.embedding.shape[1]
    tset = set(target_words)
    S_dh = {w: np.zeros((dim, dim), dtype=np.float64) for w in tset}
    S_hh = {w: np.zeros((dim, dim), dtype=np.float64) for w in tset}
    counts = {w: 0 for w in tset}

    for story in stories:
        toks = [w for seg in story for w in seg if w in model.index]
        if len(toks) < 2 * win + 1:
            continue
        embs = model.embedding[[model.index[w] for w in toks]]
        for i in range(win, len(toks) - win):
            w = toks[i]
            if w not in tset:
                continue
            h_bef = _unit(embs[i - win : i].mean(axis=0))
            h_aft = _unit(embs[i + 1 : i + 1 + win].mean(axis=0))
            dh = h_aft - h_bef
            S_dh[w] += np.outer(dh, h_bef)
            S_hh[w] += np.outer(h_bef, h_bef)
            counts[w] += 1

    ops: Dict[str, np.ndarray] = {}
    for w in tset:
        if counts[w] < 3:
            ops[w] = np.zeros((dim, dim), dtype=np.float64)
            continue
        A = (S_dh[w] / counts[w]) @ np.linalg.inv(S_hh[w] / counts[w] + l2 * np.eye(dim))
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        Ar = (U[:, :rank] * s[:rank]) @ Vt[:rank, :]
        snorm = float(s[0]) if len(s) else 1.0
        ops[w] = Ar / max(snorm, 1e-8)
    return ops, counts


def build_control_operators(
    ops: Dict[str, np.ndarray],
    dim: int,
    rank: int = 4,
    seed: int = 123,
):
    """Build matched-norm diagonal commuting, random noncommuting, and shuffled compiled controls."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))  # shared orthonormal basis for commuting control
    diag_ops, rand_ops = {}, {}

    keys = sorted(ops.keys())
    for w in keys:
        if np.linalg.norm(ops[w]) < 1e-8:
            diag_ops[w] = np.zeros((dim, dim))
            rand_ops[w] = np.zeros((dim, dim))
            continue
        # Shared-basis diagonal rank-r, spectral norm 1
        d = np.zeros(dim)
        idx = rng.choice(dim, size=rank, replace=False)
        d[idx] = rng.choice([-1.0, 1.0], size=rank)
        diag_ops[w] = Q @ np.diag(d) @ Q.T

        # Random noncommuting rank-r, spectral norm 1
        U, _ = np.linalg.qr(rng.normal(size=(dim, rank)))
        V, _ = np.linalg.qr(rng.normal(size=(dim, rank)))
        rand_ops[w] = U @ V.T

    # Shuffled compiled: permute non-zero compiled operators across words
    perm = rng.permutation(len(keys))
    shuf_ops = {keys[i]: ops[keys[perm[i]]] for i in range(len(keys))}
    return diag_ops, rand_ops, shuf_ops


def rollout_state(
    toks: List[str],
    ops: Dict[str, np.ndarray],
    s0: np.ndarray,
    alpha: float = 0.35,
) -> np.ndarray:
    s = s0.copy()
    for w in toks:
        A = ops.get(w)
        if A is not None:
            s = _unit(s + alpha * (A @ s))
    return s


def directed_B_read(model: GatedModel, toks: List[str], actor: str) -> np.ndarray:
    dim = model.embedding.shape[1]
    valid = [model.index[w] for w in toks if w in model.index]
    if len(valid) < 2 or actor not in model.index:
        return np.zeros(dim)
    B = np.zeros((dim, dim), dtype=np.float64)
    for i in range(len(valid) - 1):
        B += np.outer(model.embedding[valid[i + 1]], model.embedding[valid[i]])
    B /= max(1, len(valid) - 1)
    return B @ _unit(model.embedding[model.index[actor]])


def fit_ridge_probe(Xtr, ytr, Xte, yte, l2=1.0) -> float:
    mean = Xtr.mean(axis=0, keepdims=True)
    std = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr_n = np.hstack([(Xtr - mean) / std, np.ones((len(Xtr), 1))])
    Xte_n = np.hstack([(Xte - mean) / std, np.ones((len(Xte), 1))])
    y_pm = 2.0 * ytr - 1.0
    reg = l2 * np.eye(Xtr_n.shape[1])
    reg[-1, -1] = 0.0
    w = np.linalg.solve(Xtr_n.T @ Xtr_n + reg, Xtr_n.T @ y_pm)
    return float(np.mean((Xte_n @ w > 0.0) == yte))


def make_pairs(pred_neg: str, pred_pos: str, actors, objs, filler: str):
    """Order-reversal pairs with identical vocabulary and opposite final state."""
    rows = []
    for actor, _, poss in actors:
        for obj in objs:
            # y=1: ends in positive state (neg then pos)
            t1 = words(f"{actor} {pred_neg} {poss} {obj} . {actor} {pred_pos} {poss} {obj} . {filler}")
            # y=0: ends in negative state (pos then neg)
            t0 = words(f"{actor} {pred_pos} {poss} {obj} . {actor} {pred_neg} {poss} {obj} . {filler}")
            rows.append((t1, 1.0, actor, pred_pos))
            rows.append((t0, 0.0, actor, pred_neg))
    return rows


def main():
    print("Loading frozen ex117h GatedModel...")
    model, stream = load_model()
    disjoint_stories = [segments(s) for s in islice(stream, 600)]
    dim = model.embedding.shape[1]

    # Collect all vocabulary words appearing in our fixtures
    vocab_needed = set(
        [a[0] for a in ACTORS]
        + [a[2] for a in ACTORS]
        + OBJECTS
        + ["lost", "found", "dropped", "caught", "broke", "fixed"]
        + words(LONG_FILLER)
    )
    vocab_needed = [w for w in vocab_needed if w in model.index]

    print(f"Compiling rank-4 ridge displacement operators for {len(vocab_needed)} words...")
    ops, counts = compile_word_operators(model, disjoint_stories, vocab_needed, rank=4, l2=1.0)
    print("Predicate counts:", {w: counts.get(w, 0) for w in ("lost", "found", "dropped", "caught", "broke", "fixed")})

    diag_ops, rand_ops, shuf_ops = build_control_operators(ops, dim, rank=4, seed=123)
    s0 = _unit(np.ones(dim, dtype=np.float64))

    def feat_dict(toks, actor, last_pred):
        return {
            "additive_M": model.observe(toks),
            "directed_B": directed_B_read(model, toks, actor),
            "diag_commuting": rollout_state(toks, diag_ops, s0),
            "rand_noncomm": rollout_state(toks, rand_ops, s0),
            "shuf_compiled": rollout_state(toks, shuf_ops, s0),
            "compiled_Aw": rollout_state(toks, ops, s0),
            "last_pred_only": model.embedding[model.index[last_pred]] if last_pred in model.index else np.zeros(dim),
        }

    # Train probe on first 4 actors x first 4 objects with (lost, found)
    tr_actors, te_actors = ACTORS[:4], ACTORS[4:]
    tr_objs, te_objs = OBJECTS[:4], OBJECTS[4:]

    results = {}
    for filler_name, filler in (("short", SHORT_FILLER), ("long", LONG_FILLER)):
        tr_rows = make_pairs("lost", "found", tr_actors, tr_objs, filler)
        splits = {
            "same_pred_unseen_entities": make_pairs("lost", "found", te_actors, te_objs, filler),
            "unseen_possession_pair": make_pairs("dropped", "caught", te_actors, te_objs, filler),
            "cross_relation_pair": make_pairs("broke", "fixed", te_actors, te_objs, filler),
        }

        tr_feats = {arm: [] for arm in ARMS}
        tr_y = []
        for toks, y, actor, lp in tr_rows:
            fd = feat_dict(toks, actor, lp)
            for arm in ARMS:
                tr_feats[arm].append(fd[arm])
            tr_y.append(y)
        tr_y = np.array(tr_y)

        results[filler_name] = {}
        for sname, srows in splits.items():
            te_feats = {arm: [] for arm in ARMS}
            te_y = []
            for toks, y, actor, lp in srows:
                fd = feat_dict(toks, actor, lp)
                for arm in ARMS:
                    te_feats[arm].append(fd[arm])
                te_y.append(y)
            te_y = np.array(te_y)
            results[filler_name][sname] = {
                arm: round(fit_ridge_probe(np.array(tr_feats[arm]), tr_y, np.array(te_feats[arm]), te_y), 4)
                for arm in ARMS
            }

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex123 Order-Reversal State Recovery (Held-out Acc) ===")
    for fname, splits in results.items():
        print(f"\n[{fname} filler]")
        for sname, accs in splits.items():
            line = " | ".join(f"{a}={accs[a]:.3f}" for a in ARMS)
            print(f"  {sname:26s}: {line}")


if __name__ == "__main__":
    main()
