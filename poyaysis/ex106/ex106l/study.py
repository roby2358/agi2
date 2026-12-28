"""An external-memory head using exact variable-length keys."""

import numpy as np
from scipy.special import softmax


def encode(tokens, size):
    # All keys in a pass have the same length. Four base-2049 digits fit int64.
    key = np.zeros(tokens.shape[:-1], dtype=np.int64)
    for i in range(tokens.shape[-1]):
        key *= size
        key += tokens[..., i]
    return key


def successor_counts(train, query, size):
    """Accumulate only the keys needed by this batch, ignoring unknowns."""
    keys, rows = np.unique(encode(query, size), return_inverse=True)
    counts = np.zeros((len(keys), size), dtype=np.int32)
    width = query.shape[1]
    for i in range(0, len(train), 4096):
        windows = np.lib.stride_tricks.sliding_window_view(
            train[i : i + 4096], width + 1, axis=1
        )
        known = windows[(windows != 0).all(-1)]
        ids = encode(known[:, :-1], size)
        index = np.searchsorted(keys, ids).clip(max=len(keys) - 1)
        match = keys[index] == ids
        np.add.at(counts, (index[match], known[match, -1]), 1)
    return counts, rows


def retrieve(train, x, size, depth):
    freq = np.bincount(train.ravel(), minlength=size) + 1
    freq[0] = 0
    probs = np.tile(freq / freq.sum(), (len(x), 1))
    for width in range(1, min(depth, x.shape[1]) + 1):
        counts, rows = successor_counts(train, x[:, -width:], size)
        probs *= 10
        for i in range(0, len(x), 256):
            probs[i : i + 256] += counts[rows[i : i + 256]]
        probs /= probs.sum(1, keepdims=True)
        del counts
    return probs


def combine(base, memory):
    result = memory.copy()
    for i in range(0, len(base), 256):
        sl = slice(i, i + 256)
        result[sl, 1:] += softmax(base[sl, 1:], axis=1)
    # The omitted factor 1/2 is common to all known logits.
    np.log(result[:, 1:], out=result[:, 1:])
    return result


def variants(bank):
    train, x, base = bank["train"], bank["x"], bank["base"]
    memory = retrieve(train, x, base.shape[1], 4)
    yield "suffix_four", combine(base, memory)
    np.log(memory[:, 1:], out=memory[:, 1:])
    yield "memory_only", memory
    del memory
    for name, depth in [("suffix_two", 2), ("suffix_one", 1), ("unigram", 0)]:
        yield name, combine(base, retrieve(train, x, base.shape[1], depth))
