"""Describe successive directions in Whitman's own 48-dimensional space."""

from pathlib import Path
import json
import numpy as np
from .render import draw
from corpus import poems, spaces, unit

ROOT = Path(__file__).parent
SCALES = (1, 4, 16, 64)


def signatures(x):
    n = x.shape[-2]
    return (x @ x.swapaxes(-1, -2))[..., *np.triu_indices(n, 1)]


def blocks(tokens, s, width, center):
    ids = s["enc"](tokens)
    ids = ids[: len(ids) // width * width].reshape(-1, width)
    return unit(((s["e"][ids] - center) * (ids != 0)[..., None]).sum(1))


def collect(books, s, width, center):
    rows = []

    lags = {k: [] for k in (1, 2, 4, 8, 16)}
    for _, tokens in books:
        x = blocks(tokens, s, width, center)
        valid = np.linalg.norm(x, axis=1) > 0.99
        for lag, values in lags.items():
            ok = valid[:-lag] & valid[lag:]
            values.extend(np.sum(x[:-lag][ok] * x[lag:][ok], axis=1))
        if len(x) < 4:
            continue
        j = np.arange(len(x) - 3)
        idx = j[:, None] + np.arange(4)
        good = valid[idx].all(1)
        rows.extend(x[idx[good]])

    return (
        np.array(rows),
        {k: [len(v), float(np.mean(v))] for k, v in lags.items()},
    )


def remainder(basis, target):
    weights = target @ np.linalg.pinv(basis, rcond=1e-8)
    return np.sum((target - weights @ basis) ** 2, axis=(1, 2))


def contributions(x):
    """Extend the recent span one block at a time."""
    remaining = np.ones(len(x))
    gains = []
    for start in (2, 1, 0):
        r = remainder(x[:, start:3], x[:, 3:4])
        gains.append(float((remaining - r).mean()))
        remaining = r
    return gains + [float(remaining.mean())]


def routes(x):
    """Which earlier direction is closest, and how much of D lies outside ABC?"""
    v = signatures(x)
    last = v[:, [2, 4, 5]]
    winners = np.isclose(last, last.max(1, keepdims=True), rtol=0, atol=1e-9)
    unique = winners.sum(1) == 1
    residual = remainder(x[:, :3], x[:, 3:4])
    result = {}
    for i, key in enumerate("ABC"):
        mask = unique & winners[:, i]
        result[key] = dict(
            share=float(mask.mean()),
            nonpositive=int((mask & (last[:, i] <= 0)).sum()),
            quartiles=np.percentile(last[mask, i], [25, 50, 75]).tolist(),
            mean=v[mask].mean(0).tolist(),
        )
    return dict(
        routes=result,
        ties=int((~unique).sum()),
        outside_p25_p50_p75=np.percentile(residual, [25, 50, 75]).tolist(),
    )


def run():
    raw = list(poems())
    books = [(t, sum(p, [])) for t, p in raw]
    s = spaces([(i, i, p) for i, (_, p) in enumerate(raw)])
    center = np.average(s["e"][1:], weights=s["f"][1:], axis=0)
    output = dict(
        known=int(s["f"].sum()), total=sum(len(t) for _, t in books), scales={}
    )
    for width in SCALES:
        x, lags = collect(books, s, width, center)
        output["scales"][width] = dict(
            **routes(x),
            windows=len(x),
            lags=lags,
            forward=contributions(x),
            reverse=contributions(x[:, ::-1]),
        )
    (ROOT / "atlas.svg").write_text(draw(output["scales"]))
    (ROOT / "atlas.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    run()
