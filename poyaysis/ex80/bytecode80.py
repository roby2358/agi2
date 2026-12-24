"""Write and exercise ex80's two byte-gated lookup programs."""

import numpy as np

from evaluate import ensemble, quality
from refine import trace


def emit(h, table, rules):
    base, keys, delta = table
    index = np.zeros((384, 385), dtype="<i4")
    index.flat[keys] = np.arange(1, len(keys) + 1)
    with open(f"build/composed{h}", "wb") as f:
        np.array([len(keys) + 1], dtype="<i4").tofile(f)
        base.astype("<f8").tofile(f)
        index.tofile(f)
        np.vstack([np.zeros(128), delta]).astype("<f8").tofile(f)
        for _, q, k, codes, pair in rules:
            g = q[:, None] + k[None, :]
            g.flat[codes] += pair
            np.round(np.clip(g, 0, 1) * 255).astype("u1").tofile(f)


def evaluate(ids, ref):
    result = {}
    base = {}
    for mask, name in enumerate(["original", "local", "broad", "both"]):
        d = trace(ids, [256, 1, 1, 15, 0, 3 + mask if mask else 0])
        for kind, p in [("raw", d[2]), ("forest", ensemble("vote", d + (None,)))]:
            for split, index in [
                ("poems", slice(0, 12288)),
                ("noise", slice(12288, None)),
            ]:
                key = kind + "_" + split
                q = ref[index]
                if mask == 0:
                    base[key] = (p[index].argmax(1) == q.argmax(1)).astype(int)
                result[name + "_" + key] = quality(p[index], q, base[key])
        print(name, result[name + "_forest_poems"]["agreement"], flush=True)
    return result
