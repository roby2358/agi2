"""Disjoint operator families in a commuting square."""

import sys, json, random
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex15"))
from align import mapped, gram


def trial(seed):
    rng = random.Random(seed)
    n = 6
    eye = np.eye(n)
    domains = ["kingdom", "corporation", "fleet", "hospital"]
    a, b, c, d = [rng.sample(range(n), n) for _ in domains]

    def fit(left, right, ids):
        def op(p):
            mats = [np.outer(eye[p[i]], eye[p[0]]) for i in ids]
            return np.stack(mats + [m.T for m in mats])

        return mapped(eye[[left[0]]], eye[[right[0]]], gram(op(left), op(right)))

    full = range(1, n)
    f = fit(a, b, full)
    u = fit(a, c, full)
    v = fit(b, d, full)
    g = fit(c, d, range(1, n - 2))
    # Two anonymous leaves prevent last-slot elimination.
    via = v @ f @ np.linalg.pinv(u)
    shuffled = v @ np.roll(f, 1, axis=0) @ np.linalg.pinv(u)

    def read(m):
        return [int(m[:, i].argmax()) if m[:, i].max() > 0.1 else None for i in c[-2:]]

    incomplete = v @ f @ np.linalg.pinv(fit(a,c,range(1,n-2)))
    assert read(incomplete)==[None,None]
    observed = eye[:, a[:-2]]
    assert np.linalg.norm((v @ f - g @ u) @ observed) < 0.001
    return dict(
        seed=seed,
        permutations=[a, b, c, d],
        gold=d[-2:],
        direct=read(g),
        via=read(via),
        corrupt=read(shuffled),
        residual=float(np.linalg.norm((v @ f - g @ u) @ observed)),
        F=f.tolist(),
        G=g.tolist(),
        U=u.tolist(),
        V=v.tolist(),
    )


runs = [trial(i) for i in range(30)]
for k in ["direct", "via", "corrupt"]:
    print(k, sum(x == y for r in runs for x, y in zip(r[k], r["gold"])))
assert all(t["via"] == t["gold"] and t["direct"] == [None, None] for t in runs)
Path("results.json").write_text(json.dumps(runs) + "\n")
