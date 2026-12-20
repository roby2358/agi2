"""Causal variable-span heads on implicit ordered tensor products."""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false"
)
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "ex66"), str(ROOT)]
from candidates import pool
from prepare import diverse
from study import data
from ex65.run import extract, spans


def corpus():
    tok, x, parts, ids = data(2400)
    train = parts[0] + parts[1]
    rows = ids["discovery"] + ids["fit"]
    earlier = json.loads((ROOT / "ex66/splits.json").read_text())
    assert rows == earlier["train"]
    assert set(ids["selection"] + ids["test"]).isdisjoint(
        earlier["selection"] + earlier["test"]
    )
    return (
        tok,
        x,
        [train, *parts[2:]],
        {"train": rows, "selection": ids["selection"], "test": ids["test"]},
    )


def discover(x, train, rows):
    _, u = pool(train, x, rows)
    u = u[:, diverse(u)]
    d = json.loads((ROOT / "ex65/results.json").read_text())
    assert d["rows"] == rows
    rng = np.random.default_rng(590)
    windows = [
        s[j : j + 16]
        for s in train
        for a in np.array_split(np.arange(len(s)), 4)
        for j in [rng.integers(a[0], a[-1] - 14)]
    ]
    specs = []
    for row in d["runs"]["intact"]["widths"][1:]:
        n = row["width"]
        for group in row["recurrent_groups"]:
            options = []
            for i in group:
                h = x[windows[i]]
                err, c = extract(h @ h.T, n)
                options.append((err, i, c))
            err, i, c = min(options, key=lambda item: item[:2])
            specs.append(
                {
                    "n": n,
                    "window": i,
                    "source": windows[i].tolist(),
                    "error": err,
                    "coef": c.tolist(),
                    "support": len(group),
                }
            )
    return u, specs


def randomize(x, specs, seed):
    rng = np.random.default_rng(seed)
    out = []
    for spec in specs:
        h = x[spec["source"]]
        w, v = np.linalg.eigh(spans(h @ h.T, spec["n"]))
        use = w > w[-1] * 1e-12
        r = len(spec["coef"][0])
        q, _ = np.linalg.qr(rng.normal(size=(int(use.sum()), r)))
        c = (v[:, use] / np.sqrt(w[use])) @ q
        out.append(dict(spec, coef=c.tolist()))
    return out


def compile_group(specs):
    n = specs[0]["n"]
    source = np.array([a["source"] for a in specs])
    # Retain one ridge feature per head even when the attention metric has
    # multiple orthogonal components. Group columns by coordinate number.
    rank = np.array([len(a["coef"][0]) for a in specs])
    cols = []
    for k in range(rank.max()):
        active = np.flatnonzero(rank > k)
        c = np.stack([np.asarray(specs[i]["coef"])[:, k] for i in active])
        cols.append((active, c))
    return n, source, cols


def responses(ids, pos, gram, compiled):
    # pos is the zero-based position within the story. The caller may
    # concatenate stories since all incomplete spans and lags are masked.
    n, source, cols = compiled
    size = len(ids)
    if size < n:
        return np.zeros((size, len(source)), dtype="f")
    z = [np.zeros((size, len(ix))) for ix, c in cols]
    # Projection onto each basis column via products of aligned token cosines.
    for j in range(17 - n):
        kernel = gram[ids[: size - n + 1, None], source[None, :, j]]
        for k in range(1, n):
            kernel *= gram[ids[k : k + size - n + 1, None], source[None, :, j + k]]
        for a, (ix, c) in enumerate(cols):
            values = kernel if a == 0 else kernel[:, ix]
            z[a][n - 1 :] += values * c[:, j]
    den = np.zeros_like(z[0])
    num = np.zeros_like(den)
    for lag in range(min(17 - n, size)):
        stop = size - lag
        score = z[0][lag:] * z[0][:stop]
        for a, (ix, _) in enumerate(cols[1:], 1):
            score[:, ix] += z[a][lag:] * z[a][:stop]
        np.exp(score, out=score)
        score[pos[lag:] < lag + n - 1] = 0
        den[lag:] += score
        num[lag:] += score * z[0][:stop]
    den[pos < n - 1] = 1
    return (num / den).astype("f")


def span_features(stories, x, specs):
    from concurrent.futures import ThreadPoolExecutor

    gram = x @ x.T
    out = np.empty((sum(len(s) - 1 for s in stories), len(specs)), dtype="f")
    pos = np.concatenate([np.arange(len(s) - 1) for s in stories])
    ids = np.concatenate([s[:-1] for s in stories])
    for n in range(2, 6):
        ix = [i for i, a in enumerate(specs) if a["n"] == n]
        if not ix:
            continue
        compiled = compile_group([specs[i] for i in ix])

        def batch(start, compiled=compiled):
            left = max(0, start - 15)
            sl = slice(left, start + 1024)
            return start, responses(ids[sl], pos[sl], gram, compiled)[start - left :]

        with ThreadPoolExecutor(max_workers=5) as workers:
            for start, a in workers.map(batch, range(0, len(ids), 1024)):
                out[start : start + len(a), ix] = a
    assert np.isfinite(out).all()
    return out
