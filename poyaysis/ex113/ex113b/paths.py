"""Within-poem paths. Fit coordinates and orientation outside each fold."""

import json
import numpy as np
from corpus import split, spaces
from .atlas import ROOT, SCALES, blocks
from .motion import current, score


def swap(x, j):
    a, b, c, d = x.transpose(1, 0, 2)
    return (
        score(a, b, j)
        + 2 * score(b, c, j)
        + score(c, d, j)
        - score(a, c, j)
        - score(b, d, j)
    )


def encode(rows, s, w, center):
    for _, i, p in rows:
        tokens = sum(p, [])
        x = blocks(tokens, s, w, center)
        ok = np.linalg.norm(x, axis=1) > 0.99
        k = np.where(ok[1:] & ok[:-1])[0]
        yield i, x, k, ok, tokens


def edge(a, b):
    return np.minimum(a, b) * 2048 + np.maximum(a, b)


def train(rows, s, w, center):
    j = np.zeros((48, 48))
    seen = set()
    for _, x, k, _, tokens in encode(rows, s, w, center):
        j += current(x[k], x[k + 1])
        if w == 1:
            ids = s["enc"](tokens)
            seen.update(edge(ids[k], ids[k + 1]))
    return j, seen


def record(out, key, i, z):
    if len(z):
        out.setdefault(key, []).append(
            [i, len(z), float(((z > 1e-10) + 0.5 * (abs(z) <= 1e-10)).sum())]
        )


def summarize(rows):
    _, n, h = np.array(rows).T
    return dict(
        n=int(n.sum()),
        poems=len(rows),
        pair=float(h.sum() / n.sum()),
        poem=float(np.mean(h / n)),
    )


def examine(trainrows, test, s, w, center, out):
    j, seen = train(trainrows, s, w, center)
    seen = np.array(list(seen))
    for i, x, k, ok, tokens in encode(test, s, w, center):
        z = score(x[k], x[k + 1], j)
        record(out, "adjacent", i, z)
        if w == 1:
            ids = s["enc"](tokens)
            a, b = ids[k], ids[k + 1]
            novel = ~np.isin(edge(a, b), seen) & (a != b)
            record(out, "unseen", i, z[novel])
            record(out, "unseen_below_top64", i, z[novel & (a > 64) & (b > 64)])
            record(out, "seen_distinct", i, z[(a != b) & ~novel])
        if len(x) < 4:
            idx = np.empty((0, 4), int)
        else:
            idx = np.arange(len(x) - 3)[:, None] + np.arange(4)
        idx = idx[ok[idx].all(1)]
        paths = x[idx]
        total = swap(paths, j)
        middle = 2 * score(paths[:, 1], paths[:, 2], j)
        for name, values in [
            ("fixed_ends", total),
            ("middle", middle),
            ("flanks", total - middle),
        ]:
            record(out, name, i, values)
            if w == 1:
                u = ids[idx]
                fresh = ~np.isin(edge(u[:, 1], u[:, 2]), seen) & (u[:, 1] != u[:, 2])
                record(out, name + "_fresh_middle", i, values[fresh])
                record(out, name + "_no_top64", i, values[(u > 64).all(1)])
        # Longer jumps use the same one-step map.
        for lag in (2, 4, 8, 16):
            m = ok[lag:] & ok[:-lag]
            record(out, f"lag{lag}", i, score(x[:-lag][m], x[lag:][m], j))


def run():
    folds = split()
    out = {w: {} for w in SCALES}
    for k, test in enumerate(folds):
        rows = sum(folds[:k] + folds[k + 1 :], [])
        s = spaces(rows)
        center = np.average(s["e"][1:], weights=s["f"][1:], axis=0)
        for w in SCALES:
            examine(rows, test, s, w, center, out[w])
    results = {w: {key: summarize(v) for key, v in d.items()} for w, d in out.items()}
    (ROOT / "paths.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
