"""Compact program for category rules and sparse additive exceptions."""

import numpy as np


def compile_rules(labels, truth, base, ranking, budget):
    score, value = base
    # One rule per observed (query class, key class, equal token) triple.
    n = len(labels)
    pair = labels[:, None] * n + labels[None, :] + np.eye(n, dtype=int) * n * n
    keys, first = np.unique(pair, return_index=True)
    _, representatives = np.unique(labels, return_index=True)
    p = ranking[0][: budget[0]]
    k = ranking[1][: budget[1]]
    ds = (truth[0] - score).reshape(4, -1)
    return {
        "labels": labels,
        "keys": keys,
        "scores": score.reshape(4, -1)[:, first],
        "values": value[:, representatives],
        "pairs": p,
        "characters": k,
        "score_delta": ds[:, p],
        "value_delta": (truth[1] - value)[:, k],
    }


def expand(program):
    labels = program["labels"]
    n = len(labels)
    pair = labels[:, None] * n + labels[None, :] + np.eye(n, dtype=int) * n * n
    idx = np.searchsorted(program["keys"], pair)
    s = program["scores"][:, idx]
    v = program["values"][:, labels]
    i, j = np.unravel_index(program["pairs"], pair.shape)
    s[:, i, j] += program["score_delta"]
    v[:, program["characters"]] += program["value_delta"]
    return s, v
