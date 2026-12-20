"""Shared fixed-split, causal discovery and readout measurements for ex62–63."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex60"))
from block import BASE, attention, base
from experiment import sample

from ex59.discover import clusters, registry


def data(skip=0):
    tok, x, *_ = base()
    train, extra, ids = sample(
        tok, json.loads((BASE / "results.json").read_text()), 1100 + skip
    )
    assert (
        ids[5000:5100].tolist()
        == json.loads((ROOT / "ex60/results.json").read_text())["held_out_rows"]
    )
    assert (
        ids[5100:5600].tolist()
        == json.loads((ROOT / "ex60/sweep.json").read_text())["confirmation_rows"]
    )
    return (
        tok,
        x,
        [train[:500], train[500:], extra[-600:-500], extra[-500:]],
        {
            "discovery": ids[:500].tolist(),
            "fit": ids[500:5000].tolist(),
            "selection": ids[-600:-500].tolist(),
            "test": ids[-500:].tolist(),
        },
    )


def discover(stream):
    ranges = np.split(
        np.arange(sum(map(len, stream))), np.cumsum(list(map(len, stream)))[:-1]
    )
    meta, b, c = registry(ranges, np.vstack(stream))
    if not meta:
        return (
            {
                "candidates": 0,
                "count": 0,
                "repeated": 0,
                "ranks": [],
                "median_error": None,
                "repeated_windows": 0,
                "repeated_stories": 0,
            },
            np.empty((0, 4096)),
            [],
            None,
        )
    stats, groups, _ = clusters(c, meta, np.arange(len(meta)))
    row = stats["0.9"]
    row.update(
        candidates=len(meta),
        ranks=np.bincount([m["rank"] for m in meta]).tolist(),
        median_error=float(np.median([m["error"] for m in meta])),
    )
    windows = {
        (meta[i]["story"], meta[i]["offset"])
        for g in groups
        if g["stories"] > 1
        for i in g["members"]
    }
    row.update(
        repeated_windows=len(windows), repeated_stories=len({i for i, j in windows})
    )
    top = np.stack(
        [(b[i] @ b[i].T).ravel() / np.sqrt(meta[i]["rank"]) for i in row["reps"]]
    )
    pool = [
        dict(
            **meta[g["rep"]],
            candidate=g["rep"],
            support=g["support"],
            stories=g["stories"],
        )
        for g in groups
        if g["stories"] >= 2 and meta[g["rep"]]["rank"] == 1
    ]
    u = np.column_stack([b[p["candidate"]] for p in pool]) if pool else None
    return row, top, pool, u


def heads(h, u):
    return attention(h, u, np.arange(len(h)))[0]


def batches(stream, stories, u=None):
    for start in range(0, len(stream), 32):
        items = stream[start : start + 32]
        z = np.vstack([(heads(h, u) if u is not None else h)[:-1] for h in items])
        yield (
            np.column_stack((np.ones(len(z)), z)),
            np.concatenate([s[1:] for s in stories[start : start + 32]]),
        )


def moments(stream, stories, v, u=None):
    width = 1 + (u.shape[1] if u is not None else stream[0].shape[1])
    gram = np.zeros((width, width))
    rhs = np.zeros((v, width))
    for z, t in batches(stream, stories, u):
        gram += z.T @ z
        np.add.at(rhs, t, z)
    return gram, rhs.T


def fit(m, subset=None):
    g, b = m
    if subset is not None:
        idx = [0] + [i + 1 for i in subset]
        g, b = g[np.ix_(idx, idx)], b[idx]
    return np.linalg.solve(g + np.diag([0] + [1] * (len(g) - 1)), b)


def select(pool, u, train, val, methods):
    g, b = val

    def loss(ids):
        w = fit(train, ids)
        idx = [0] + [i + 1 for i in ids]
        return float(1 + np.sum(w * (g[np.ix_(idx, idx)] @ w - 2 * b[idx])) / g[0, 0])

    empty = loss([])
    for i, p in enumerate(pool):
        p["standalone_gain"] = empty - loss([i])
    sim = (u.T @ u) ** 2
    choices = {}
    for method in methods:
        rng = (
            np.random.default_rng(int(method[6:]))
            if method.startswith("random")
            else None
        )
        ids = []
        gains = []
        previous = empty
        for _ in range(12):
            eligible = [
                i for i in range(len(pool)) if all(sim[i, j] < 0.9 for j in ids)
            ]
            if not eligible:
                break

            def key(i, ids=ids, method=method):
                p = pool[i]
                return (
                    loss(ids + [i])
                    if method == "incremental"
                    else -p["standalone_gain"]
                    if method == "standalone"
                    else 0,
                    -p["stories"],
                    -p["support"],
                    p["error"],
                    p["candidate"],
                )

            i = int(rng.choice(eligible)) if rng else min(eligible, key=key)
            ids.append(i)
            current = loss(ids)
            gains.append(previous - current)
            previous = current
        n = next((i for i, gain in enumerate(gains) if gain <= 0), len(ids))
        choices[method] = {
            "ids": ids,
            "gains": gains,
            "positive_prefix": n,
            "selection_loss": previous,
        }
    return choices


def evaluate(stream, stories, w, u=None):
    rows = []
    preds = []
    for z, t in batches(stream, stories, u):
        scores = z @ w
        pred = scores.argmax(1)
        truth = scores[np.arange(len(t)), t]
        error = 1 + np.einsum("ij,ij->i", scores, scores) - 2 * truth
        # Use ascending token ID to resolve tied scores.
        rank = (scores > truth[:, None]).sum(1)
        ties = (scores == truth[:, None]).sum(1) > 1
        for i in np.flatnonzero(ties):
            rank[i] += np.sum(scores[i, : t[i]] == truth[i])
        rows.append(np.column_stack((error, pred == t, rank < 5, np.ones(len(t)))))
        preds.append(pred)
    return np.add.reduceat(
        np.vstack(rows), np.r_[0, np.cumsum([len(s) - 1 for s in stories])[:-1]], axis=0
    ), np.concatenate(preds)


def scores(rows):
    a = rows.sum(0)
    return {
        "loss": float(a[0] / a[3]),
        "top1": float(a[1] / a[3]),
        "top5": float(a[2] / a[3]),
        "hits": a[1:3].astype(int).tolist(),
        "positions": int(a[3]),
    }


def compare(a, b):
    d = a - b
    d[:, 3] = a[:, 3]
    samples = np.random.default_rng(620).integers(len(a), size=(2000, len(a)))
    totals = d[samples].sum(1)
    return dict(
        zip(
            ("loss", "top1", "top5"),
            np.quantile(
                totals[:, :3] / totals[:, 3:], [0.025, 0.975], axis=0
            ).T.tolist(),
        )
    )
