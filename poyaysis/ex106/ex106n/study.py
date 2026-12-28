"""Align four independent lag-specific forecasts at the next word."""

import numpy as np

from ex106m.study import apply, at_lag, prior


def combine(x, heads, p, lags, weights):
    out = np.broadcast_to(np.log(p), (len(x), len(p))).copy()
    for head, lag, weight in zip(heads, lags, weights, strict=True):
        out += weight * apply(head, x[:, -lag])
    return out


def variants(bank):
    p = prior(bank)
    x = bank["x"]
    lags = [1, 2, 3, 4]
    weights = [1 / lag for lag in lags]
    heads = [at_lag(bank, p, lag) for lag in lags]
    yield "aligned", combine(x, heads, p, lags, weights)
    yield "immediate", apply(heads[0], x[:, -1]) + np.log(p)
    yield "equal_average", combine(x, heads, p, lags, [0.25] * 4)
    yield "exchanged", combine(x, heads, p, [1, 4, 3, 2], weights)
    yield "lag_four", apply(heads[3], x[:, -4]) + np.log(p)
