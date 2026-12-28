"""Estimate the local coding gain of knowing the call's suffix."""

import numpy as np


def pair_index(left, right, size):
    return left.astype(np.int32) * size + right


def smooth(count, support, prior):
    return (count + 10 * prior) / (support + 10)


class Conditional:
    def __init__(self, train, size):
        self.size = size
        freq = np.bincount(train.ravel(), minlength=size) + 1
        self.unigram = freq / freq.sum()
        pairs = pair_index(train[:, :-1], train[:, 1:], size)
        self.pair = np.bincount(pairs.ravel(), minlength=size**2).reshape(size, size)
        self.outgoing = self.pair.sum(1)
        # Final pairs have no observed successor and contribute no support.
        self.support = np.bincount(pairs[:, :-1].ravel(), minlength=size**2)
        triples = pairs[:, :-1].astype(np.int64)
        triples *= size
        triples += train[:, 2:]
        self.sorted = triples.ravel()
        self.sorted.sort()

    def bigram(self, a, b):
        return smooth(self.pair[a, b], self.outgoing[a], self.unigram[b])

    def trigram(self, a, b, c):
        context = pair_index(a, b, self.size)
        key = context.astype(np.int64) * self.size + c
        end = np.searchsorted(self.sorted, key, side="right")
        start = np.searchsorted(self.sorted, key, side="left")
        return smooth(end - start, self.support[context], self.bigram(b, c))


def score(bank):
    counts = Conditional(bank["train"], len(bank["terms"]))
    x, y = bank["x"], bank["y"]
    a, b = x[:, -2, None], x[:, -1, None]
    c, d = y[..., 0], y[..., 1]
    first = np.log2(counts.trigram(a, b, c) / counts.unigram[c])
    second = np.log2(counts.trigram(b, c, d) / counts.bigram(c, d))
    gain = first + second
    rest = counts.trigram(y[..., :-2], y[..., 1:-1], y[..., 2:])
    alone = (
        np.log2(counts.unigram[c])
        + np.log2(counts.bigram(c, d))
        + np.log2(rest).sum(-1)
    )
    return {
        "saved_bits": gain,
        "one_word": np.log2(counts.bigram(b, c) / counts.unigram[c]),
        "second": second,
        "with_call": alone + gain,
        "alone": alone,
    }
