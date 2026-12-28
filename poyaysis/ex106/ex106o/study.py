"""Contrast one-step and eight-step forecasts for the same input."""

import numpy as np
from scipy.special import softmax

from ex106m.study import apply, at_lag, prior


def subtract(local, background):
    residual = np.maximum(local - 0.5 * background, 0)
    residual /= residual.sum(1, keepdims=True)
    return np.log(0.9 * residual + 0.1 * local)


def variants(bank):
    p = prior(bank)
    last = bank["x"][:, -1]
    near, far = (at_lag(bank, p, d) for d in (1, 8))
    p[0] = 0
    p /= p.sum()
    bias = np.log(p.clip(1e-100))
    local = softmax(apply(near, last) + bias, axis=1)
    background = softmax(apply(far, last) + bias, axis=1)
    yield "differential", subtract(local, background)
    yield "immediate", np.log(local)
    yield "unigram_background", subtract(local, p)
    yield "logit_difference", np.log(local) - 0.5 * (np.log(background) - bias)
