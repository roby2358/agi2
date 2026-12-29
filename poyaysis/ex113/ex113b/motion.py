"""Oriented motion in fixed coordinates, with poem groups left out in turn."""

import json
import numpy as np
from corpus import split, spaces
from .atlas import ROOT, SCALES, blocks


def current(x, y):
    m = x.T @ y
    return m - m.T


def score(x, y, j):
    return ((x @ j) * y).sum(1)


def pairs(rows, s, width, center):
    chunks = []
    for group, i, p in rows:
        a = blocks(sum(p, []), s, width, center)
        if len(a) < 2:
            continue
        ok = np.linalg.norm(a, axis=1) > 0.99
        k = np.where(ok[1:] & ok[:-1])[0]
        chunks.append((a[k], a[k + 1], np.full(len(k), i)))
    return tuple(map(np.concatenate, zip(*chunks)))


def describe(folds, s, width, center):
    data = [pairs(rows, s, width, center) for rows in folds]
    currents = [current(x, y) for x, y, _ in data]
    results = []
    for k, (x, y, ids) in enumerate(data):
        j = sum(currents) - currents[k]
        forward = score(x, y, j)
        results.append((forward, ids))
    z = np.concatenate([r[0] for r in results])
    ids = np.concatenate([r[1] for r in results])
    credit = (z > 1e-10) + 0.5 * (abs(z) <= 1e-10)
    return dict(
        n=len(z),
        poems=len(set(ids)),
        pair=float(credit.mean()),
        poem=float(np.mean([credit[ids == i].mean() for i in set(ids)])),
        folds=[float(credit[np.isin(ids, np.unique(r[1]))].mean()) for r in results],
    )


def run():
    folds = split()
    s = spaces(sorted(sum(folds, []), key=lambda row: row[1]))
    out = {}
    for skip in (0, 64, 256):
        t = dict(s)
        t["ix"] = {w: i for w, i in s["ix"].items() if i > skip}
        t["enc"] = lambda line: np.array([t["ix"].get(w, 0) for w in line], dtype=int)
        center = np.average(s["e"][skip + 1 :], weights=s["f"][skip + 1 :], axis=0)
        out[skip] = {w: describe(folds, t, w, center) for w in SCALES}
    (ROOT / "motion.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
