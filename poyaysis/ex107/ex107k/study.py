"""Compare the true join with cuts inside the same passage."""

import numpy as np
from recognize import BANDS, join


def cut_scores(heads, z):
    # Every incoming position has at least 12 earlier words.
    out = np.zeros((len(z), 24))
    for h, (lo, hi) in zip(heads, BANDS, strict=True):
        lags = range(lo, min(hi, 12) + 1)
        for lag in lags:
            out += h[z[:, 12 - lag : 36 - lag], z[:, 12:]] / (len(lags) * len(heads))
    return out


def seam(cuts, n):
    means = np.mean([cuts[:, i : i + 12] for i in range(n)], axis=0)
    return means[:, 6] - np.delete(means, 6, axis=1).mean(1)


def longest(x, y):
    # Longest contiguous token match, independent of position.
    count = np.zeros_like(x, dtype=np.int16)
    best = np.zeros(len(x))
    for token in y.T:
        count[:, 1:] = count[:, :-1]
        count[:, 0] = 0
        count = (count + 1) * (x == token[:, None])
        best = np.maximum(best, count.max(1))
    return best


def evidence(heads, broad, x, y):
    cuts = cut_scores(heads, np.hstack([x, y]))
    boundary = np.mean(
        [join(h, x, y, b) for h, b in zip(heads, BANDS, strict=True)], axis=0
    )
    left, right = broad[x].sum(1), broad[y].sum(1)
    topic = (left * right).sum(1)
    topic /= np.maximum(
        np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1), 1e-12
    )
    return np.column_stack(
        [
            boundary,
            topic,
            cuts[:, 12:].min(1),
            seam(cuts[:, 6:], 1),
            seam(cuts[:, 6:], 3),
            cuts[:, 12],
            longest(x, y),
        ]
    )


def batched(heads, broad, x, y):
    return np.vstack(
        [
            evidence(heads, broad, x[i : i + 256], y[i : i + 256])
            for i in range(0, len(x), 256)
        ]
    )


def score(bank):
    x, y = bank["x"], bank["y"]
    z = bank["E"] @ bank["T"]
    heads = z @ bank["E"].T
    train = bank["train"][:4000]
    reference = batched(heads, z[3], train[:, :24], train[:, 24:])[:, :3]
    raw = batched(heads, z[3], np.repeat(x, y.shape[1], 0), y.reshape(-1, 12))
    features = raw.reshape(*y.shape[:2], -1)
    boundary, topic, weakest, one, three, absolute, copy = features.transpose(2, 0, 1)
    normalized = (features[:, :, :3] - reference.mean(0)) / reference.std(0)
    mix = normalized.mean(2)
    return dict(
        seam=one,
        three=three,
        absolute=absolute,
        weakest=weakest,
        immediate=heads[0][x[:, None, -1], y[:, :, 0]],
        join_all=boundary,
        broad=topic,
        mix=mix,
        guarded=mix - np.maximum(copy - 3, 0),
    )
