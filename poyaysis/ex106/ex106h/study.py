"""Query/key normalization with fixed per-head RMS scaling."""

import numpy as np
from scipy.special import logsumexp

from ex106b.heads import BANDS


def normalize(rows, power):
    return (
        rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12) ** power
    )


def rms(q, k):
    # Frobenius norm of Q K^T via two small Gram matrices.
    return np.sqrt(np.sum((q.T @ q) * (k.T @ k)) / (len(q) * len(k)))


def read(x, factors, powers):
    output = np.zeros((len(x), len(factors[0])))
    heads = 0
    for h, (lo, hi) in enumerate(BANDS):
        if x.shape[1] < lo:
            continue
        query, key = factors[2 * h : 2 * h + 2]
        q = normalize(query, powers[0])
        k = normalize(key, powers[1])
        gain = rms(query, key) / np.sqrt(q.shape[1]) / rms(q, k)
        ids = x[:, max(0, x.shape[1] - hi) : x.shape[1] - lo + 1]
        average = sum(q[position] for position in ids.T) / ids.shape[1]
        output += (average @ k.T) * gain
        heads += 1
    return output / heads


def gain_on_construction(train, factors, powers):
    # Small fixed grid on genuine construction continuations.
    rows = train[train[:, 24] != 0][:1024]
    logits = read(rows[:, :24], factors, powers)[:, 1:]
    correct = logits[np.arange(len(rows)), rows[:, 24] - 1]

    def loss(gain):
        return np.mean(logsumexp(logits * gain, axis=1) - correct * gain)

    return min((0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8), key=loss)


def variants(bank):
    factors = np.split(bank["E"] @ bank["W"], 8, axis=1)
    for name, powers in (
        ("both", (1, 1)),
        ("query", (1, 0)),
        ("key", (0, 1)),
        ("half", (0.5, 0.5)),
    ):
        yield name, read(bank["x"], factors, powers)
    for name, powers in (("base", (0, 0)), ("query", (1, 0))):
        gain = gain_on_construction(bank["train"], factors, powers)
        yield f"{name}_gain_{gain}", read(bank["x"], factors, powers) * gain
