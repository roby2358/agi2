"""Restore the base rate removed when taking pointwise mutual information."""

import numpy as np


def variants(bank):
    size = len(bank["terms"])
    train = bank["train"]
    freq = np.bincount(train.ravel(), minlength=size) + 1
    prior = freq / freq.sum()
    bias = np.log(prior)
    score = bank["base"]
    capped = 3 * np.tanh(0.35 * score / 3)
    yield "calibrated", capped + bias
    yield "uncapped", 0.35 * score + bias
    yield "prior_plus_raw", score + bias
    yield "prior", np.broadcast_to(bias, score.shape)
    yield "capped_only", capped
    pairs = train[:, :-1].astype(np.int32) * size + train[:, 1:]
    counts = np.bincount(pairs.ravel(), minlength=size**2).reshape(size, size)
    yield "bigram", np.log(counts[bank["x"][:, -1]] + 10 * prior)
