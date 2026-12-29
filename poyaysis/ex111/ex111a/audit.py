"""Check the states before applying any decoding or abstention rule."""

from itertools import combinations, product
import json
import numpy as np
from .lending import ROOT, PAIRS, groups, examples, changes, fit


def distances(pair, objects, mode):
    x = examples(pair, objects)
    y = changes(x, groups(pair, mode == "paired"))
    w, _, _ = fit(x, y, mode, 111)
    a, b = pair
    item, other = objects
    first = w[8 * a] + w[8 * b + item]
    second = w[8 * b] + w[8 * a + item]
    third = w[8 * a] + w[8 * b + other]
    return np.linalg.norm(first - second), np.linalg.norm(first - third)


if __name__ == "__main__":
    out = {}
    for mode in ("entry", "paired", "similarity"):
        d = np.array(
            [
                distances(pair, objects, mode)
                for pair, objects in product(PAIRS, combinations(range(1, 8), 2))
            ]
        )
        out[mode] = dict(
            collisions=(d < 1e-9).sum(0).tolist(),
            minimum=d.min(0).tolist(),
            maximum=d.max(0).tolist(),
        )
    print(out)
    (ROOT / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
