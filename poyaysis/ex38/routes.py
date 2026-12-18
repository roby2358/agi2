"""Separate address recovery from path execution."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex37"))
from experiment import graph, paths


def trial(z, t, p):
    src, mid, end = p.T
    op = (z.T @ (t @ z)) @ np.linalg.pinv(z.T @ z)
    step = z[src] @ op.T
    decoded = (step @ z.T).argmax(1)
    exact = (t @ t[:, src]).T.tocsr()
    assert np.all(exact[np.arange(len(p)), end].A1 > 0)

    def hit(scores):
        return int(sum(scores.argmax(1) == end))

    return [
        len(p),
        hit(step @ op.T @ z.T),
        hit(z[decoded] @ op.T @ z.T),
        hit((exact @ z) @ z.T),
        int(sum(exact.getnnz(1) == 1)),
    ]


if __name__ == "__main__":
    with np.load("model.npz") as d:
        z = d["z"]
        for verb in d["verbs"]:
            t = graph(d, len(z), verb)
            p = paths(t)
            if len(p):
                print(verb, trial(z, t, p))
        # Split each edge into its two possible directions to check branch preservation.
        t = graph(d, len(z), "in")
        for order in [t, t.T.tocsr()]:
            routes = (order @ order).T.tocsr()
            routes.setdiag(0)
            routes.eliminate_zeros()
            for low, high in [(2, 5), (6, 20), (21, len(z))]:
                q = np.flatnonzero(
                    (routes.getnnz(1) >= low) & (routes.getnnz(1) <= high)
                )
                if not len(q):
                    continue
                sub = routes[q]
                scores = (sub @ z) @ z.T
                best = scores.argmax(1)
                ok = sub[np.arange(len(q)), best].A1 > 0
                print(low, len(q), sum(ok))
                if not all(ok):
                    i = np.flatnonzero(~ok)[0]
                    print(
                        d["words"][q[i]],
                        d["words"][best[i]],
                        d["words"][sub[i].indices[:6]],
                    )
