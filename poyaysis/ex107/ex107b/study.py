"""Measure the information content of lexical overlap."""

import numpy as np


def inverse_frequency(train, size):
    rows = np.sort(train, axis=1)
    distinct = np.ones_like(rows, dtype=bool)
    distinct[:, 1:] = rows[:, 1:] != rows[:, :-1]
    df = np.bincount(rows[distinct], minlength=size)
    return np.log2((len(rows) + 1) / (df + 1))


def score(bank):
    x, y = bank["x"], bank["y"]
    idf = inverse_frequency(bank["train"], len(bank["terms"]))
    # Count only the last occurrence of each content word in the call.
    width = x.shape[1]
    later = np.triu(np.ones((width, width), dtype=bool), 1)
    repeated = ((x[:, :, None] == x[:, None, :]) & later).any(-1)
    keep = bank["content"][x] & ~repeated
    present = (x[:, None, :, None] == y[:, :, None, :]).any(-1)
    shared = keep[:, None, :] & present
    bits = shared * idf[x][:, None, :]
    decay = np.exp2((np.arange(width) - width + 1) / 6)
    return {
        "shared_bits": bits.sum(-1),
        "distinct": shared.sum(-1),
        "recent_bits": bits @ decay,
    }
