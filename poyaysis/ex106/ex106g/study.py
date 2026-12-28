"""Give each ex106b head its own linear recency slope."""

import numpy as np
from scipy.special import softmax

from ex106b.heads import BANDS


def read(bank, factors, scale):
    x = bank["x"]
    output = np.zeros_like(bank["base"])
    heads = 0
    for h, (lo, hi) in enumerate(BANDS):
        distances = np.arange(lo, min(hi, x.shape[1]) + 1)
        if not len(distances):
            continue
        weights = softmax(-np.log(2) * distances / (scale * 2**h))
        q, k = factors[2 * h : 2 * h + 2]
        query = sum(w * q[x[:, -d]] for w, d in zip(weights, distances, strict=True))
        output += (query @ k.T) / np.sqrt(q.shape[1])
        heads += 1
    return output / heads


def variants(bank):
    factors = np.split(bank["E"] @ bank["W"], 8, axis=1)
    for name, scale in (("recency", 1), ("slow", 4), ("fast", 0.25), ("primacy", -1)):
        yield name, read(bank, factors, scale)
