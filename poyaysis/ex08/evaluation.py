import numpy as np


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-14)


def score(pred, y, truth):
    sims = np.round(unit(pred) @ unit(y).T, 10)
    target = sims[np.arange(len(pred)), truth, None]
    ahead = (sims > target).sum(1)
    tied = (sims == target).sum(1)
    harmonic = np.r_[0, np.cumsum(1 / np.arange(1, len(y) + 1))]
    return (
        np.clip((1 - ahead) / tied, 0, 1).mean(),
        np.clip((3 - ahead) / tied, 0, 1).mean(),
        ((harmonic[ahead + tied] - harmonic[ahead]) / tied).mean(),
    )


def error(f, x, y):
    l, r = f @ x, y @ f
    return np.linalg.norm(l - r) / max(1e-14, np.linalg.norm(l) + np.linalg.norm(r))
