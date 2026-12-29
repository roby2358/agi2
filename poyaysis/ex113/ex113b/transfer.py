"""Scale transfer, invariant planes, and the information supplied by an endpoint."""

import json
import numpy as np
from corpus import split, spaces
from .paths import encode, record, summarize
from .motion import score
from .atlas import ROOT, SCALES


def fit(rows, s, w, center):
    m = np.zeros((48, 48))
    gram = np.eye(48) * 3
    cross = np.zeros_like(m)
    for _, x, k, ok, _ in encode(rows, s, w, center):
        m += x[k].T @ x[k + 1]
        keep = ok[3:] & ok[:-3]
        a, d = x[:-3][keep], x[3:][keep]
        gram += a.T @ a
        cross += a.T @ d
    return m, np.linalg.solve(gram, cross)


def planes(j, r):
    # A real skew operator rotates on orthogonal two-dimensional planes.
    _, u = np.linalg.eigh(j.T @ j)
    f = u[:, -r:].T
    t = f @ j @ f.T
    return f, t


def modes(j):
    for r in (2, 4, 8, 16, 32):
        f, t = planes(j, r)
        yield r, f.T @ t @ f, np.linalg.norm(f @ j - t @ f) / np.linalg.norm(j)


def routes(paths, m, p):
    a, b, c, d = paths.transpose(1, 0, 2)
    j = m - m.T
    h = m + m.T
    middle = 2 * score(b, c, j)
    left = score(a, b - c, j)
    right = score(d, b - c, j)
    sym = score(a - d, b - c, h)
    actual = middle + left + right
    yield "cosine", np.sum((a - d) * (b - c), axis=1)
    yield "cosine_prefix", np.sum(a * (b - c), axis=1)
    yield "middle", middle
    yield "left_only", left
    yield "right_only", right
    yield "prefix", middle + left
    yield "repeat_A", middle + 2 * left
    yield "estimate_D", middle + left + score(a @ p, b - c, j)
    yield "actual_D", actual
    yield "symmetric", sym
    yield "full", actual + sym
    yield "full_prefix", middle + left + score(a, b - c, h)
    yield "full_estimate", middle + left + score(a @ p, b - c, j) + score(
        a - a @ p, b - c, h
    )


def unique_blocks(ids, idx, w, s, center):
    # Count the number of distinct blocks containing each type per window.
    u = ids[idx[:, :, None] * w + np.arange(w)]
    keep = np.zeros_like(u, dtype=bool)
    for i, row in enumerate(u):
        shared = np.bincount(np.concatenate([np.unique(b) for b in row]))
        keep[i] = (row != 0) & (shared[row] == 1)
    ok = keep.any(2).all(1)
    from corpus import unit

    return ok, unit(((s["e"][u[ok]] - center) * keep[ok, ..., None]).sum(2))


def examine(test, s, w, center, fits, out, details):
    m, p = fits[w]
    j = m - m.T
    operators = {f"from_{u}": v - v.T for u, (v, _) in fits.items()}
    for rank, t, err in modes(j):
        operators[f"rank_{rank}"] = t
        details.append([rank, float(err), float(np.sum(t * t) / np.sum(j * j))])
    for i, x, k, ok, tokens in encode(test, s, w, center):
        for key, t in operators.items():
            record(out, key, i, score(x[k], x[k + 1], t))
        idx = np.arange(max(0, len(x) - 3))[:, None] + np.arange(4)
        idx = idx[ok[idx].all(1)]
        if not len(idx):
            continue
        ids = s["enc"](tokens)
        if w >= 4:
            valid, clean = unique_blocks(ids, idx, w, s, center)
            for label, data in [("matched", x[idx[valid]]), ("clean", clean)]:
                for key, z in routes(data, m, p):
                    if key in ("cosine", "symmetric", "actual_D", "full"):
                        record(out, label + "_" + key, i, z)
        for key, z in routes(x[idx], m, p):
            record(out, key, i, z)
            if w == 1:
                record(out, key + "_rare", i, z[(ids[idx] > 64).all(1)])


def run():
    folds = split()
    out = {w: {} for w in SCALES}
    details = {w: [] for w in SCALES}
    for k, test in enumerate(folds):
        rows = sum(folds[:k] + folds[k + 1 :], [])
        s = spaces(rows)
        center = np.average(s["e"][1:], weights=s["f"][1:], axis=0)
        fits = {w: fit(rows, s, w, center) for w in SCALES}
        for w in SCALES:
            examine(test, s, w, center, fits, out[w], details[w])
    results = {w: {key: summarize(v) for key, v in d.items()} for w, d in out.items()}
    (ROOT / "transfer.json").write_text(
        json.dumps(dict(scores=results, planes=details), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
