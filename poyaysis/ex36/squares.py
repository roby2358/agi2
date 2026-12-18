from itertools import permutations
import numpy as np, sys, json
from pathlib import Path


def discover(edges):
    unique = {}
    for a, b, m, src in edges:
        unique.setdefault((a, b, src), m)
    result = {}
    for a, b, c, d in permutations(range(8), 4):

        def get(i, j):
            return [(s, m) for (x, y, s), m in unique.items() if (x, y) == (i, j)]

        for sf, f in get(a, b):
            for su, u in get(a, c):
                if np.linalg.cond(u) > 100:
                    continue
                for sv, v in get(b, d):
                    for sg, g in get(c, d):
                        if (
                            len({sf, su, sv, sg}) < 4
                            or np.linalg.matrix_rank(g, tol=0.01) != 2
                        ):
                            continue
                        # g estimated on rank-two input plane
                        _, _, vh = np.linalg.svd(g)
                        plane = vh[:2].T
                        shortcut = v @ f @ np.linalg.inv(u)
                        err = np.linalg.norm((shortcut - g) @ plane)
                        if err < 0.05:
                            result[a, b, c, d] = err, shortcut
    return result


def trial(seed):
    rng = np.random.default_rng(seed)
    frames = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(8)]
    # only calibration vectors e1, e2, e3, e1+e2 are observed
    anchors = np.array([[1.0, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 0]])
    hidden = np.array([0.1, 0.2, 1.0])
    a, b, c, d = rng.permutation(8)[:4].tolist()
    edges = []

    def add(i, j, partial=False, bad=False):
        z = anchors[:, :2] if partial else anchors
        x = frames[i] @ z
        y = frames[j] @ z + rng.normal(size=z.shape) * 0.003
        if bad:
            y = rng.normal(size=y.shape)
        edges.append((i, j, y @ np.linalg.pinv(x), len(edges)))

    add(a, b)
    add(a, c)
    add(b, d)
    add(c, d, True)
    for i, j in permutations(range(8), 2):
        if not any(e[:2] == (i, j) for e in edges) and rng.random() < 0.42:
            add(i, j, rng.random() < 0.25, True)
    rng.shuffle(edges)
    res = discover(edges)
    # duplicate every source, add a reverse edge from the same evidence
    e = next(t for t in edges if t[:2] == (a, b))
    rev = (b, a, np.linalg.inv(e[2]), e[3])
    assert discover(edges + edges + [rev]).keys() == res.keys()
    assert discover(edges + edges).keys() == res.keys()
    key = (a, b, c, d)
    direct = next(t[2] for t in edges if t[:2] == (c, d))
    test = frames[c] @ hidden
    truth = frames[d] @ hidden
    err, m = res.get(key, (99, np.zeros((3, 3))))

    def good(op):
        return bool(np.linalg.norm(op @ test - truth) < 0.05)

    # intervention on discovered bridge, same-source and wrong-output controls
    def replace(index, fn):
        return [
            (i, j, *fn(m, s)) if s == index else (i, j, m, s) for i, j, m, s in edges
        ]

    assert key not in discover(replace(1, lambda m, s: (m @ np.diag([1, 1, 1e-8]), s)))
    assert key not in discover(replace(2, lambda m, s: (m, 0)))
    assert key not in discover(replace(2, lambda m, s: (-m, s)))
    reflect = frames[d] @ np.diag([1, 1, -1]) @ frames[d].T
    blind = discover(replace(2, lambda m, s: (reflect @ m, s)))
    assert key in blind and not good(blind[key][1])
    if seed == 0:
        np.savez("shortcut.npz", matrix=m, test=test, truth=truth)
    return [
        key,
        len(res),
        err,
        good(m),
        good(direct),
        float(np.linalg.norm(m @ test - truth)),
    ]


if "build" in sys.argv:
    rows = [trial(i) for i in range(60)]
    print(
        rows[0],
        sum(x[1] for x in rows),
        sum(x[3] for x in rows),
        sum(x[4] for x in rows),
    )
    Path("results.json").write_text(json.dumps(rows) + "\n")
else:
    with np.load("shortcut.npz") as z:
        assert np.linalg.norm(z["matrix"] @ z["test"] - z["truth"]) < 0.05
