"""Compile four fixed attention operations over frozen corpus evidence."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np

WIDTH = 5
SLOTS = list(combinations(range(WIDTH), 3))


def contexts(rows):
    # Columns are current ID followed by predecessors, most recent first.
    return np.concatenate(
        [
            np.lib.stride_tricks.sliding_window_view(
                np.pad(row, (WIDTH, 0)), WIDTH + 1
            )[:, ::-1]
            for row in rows
        ]
    )


def pointers(row):
    for a, b, c in SLOTS:
        if row[a] and row[b] and row[c]:
            yield (a, b, c, int(row[a]), int(row[b]), int(row[c]))


def reference(rows):
    x = contexts(rows)
    valid = x[:, 0] != 0
    source = x[:, 1:]
    index = defaultdict(list)
    for i in np.flatnonzero(valid):
        for key in pointers(source[i]):
            index[key].append(i)
    stable = np.zeros(source.shape)
    shift = np.zeros_like(stable)
    supported = np.zeros(len(x), bool)
    for i in np.flatnonzero(valid):
        neighbors = set()
        for key in pointers(source[i]):
            neighbors.update(index[key])
        neighbors.discard(i)
        if len(neighbors) < 8:
            continue
        supported[i] = True
        matches = x[sorted(neighbors)]
        same = matches[:, 1:] == source[i]
        stable[i] = same.mean(0)
        _, ends = np.unique(matches[:, 0], return_inverse=True)
        marginal = np.bincount(ends) / len(ends)
        for j in range(WIDTH):
            freq = np.bincount(ends[same[:, j]], minlength=len(marginal))
            conditional = (freq + 4 * marginal) / (freq.sum() + 4)
            shift[i, j] = 0.5 * np.abs(conditional - marginal).sum()
    return {"x": x, "stable": stable, "shift": shift, "supported": supported}


@dataclass(frozen=True)
class Program:
    # A one-hot query selects a key coordinate, one per attention head.
    query: np.ndarray

    def attend(self, features, mask):
        logits = features @ self.query.T
        logits = np.where(mask[:, :, None], logits, -np.inf)
        maximum = logits.max(axis=1, keepdims=True)
        weights = np.exp(logits - np.where(np.isfinite(maximum), maximum, 0))
        return weights / weights.sum(axis=1, keepdims=True).clip(1e-30)


def precompile():
    return Program(np.eye(4))


def local(ref):
    x = ref["x"]
    src = x[:, 1:]
    target = x[:, 0]
    mask = (src != 0) & (target[:, None] != 0)
    m = ref["stable"]
    variation = 1 - m
    distinction = variation * ref["shift"]
    features = np.stack((m, variation, distinction), axis=-1)
    usable = ref["supported"][:, None, None] & (
        (features * mask[:, :, None]).sum(1, keepdims=True) > 0
    )
    features = np.where(usable, features, 1.0)
    return src, target, mask, features


def scatter(src, target, weights, n):
    # A weighted sum of one-hot values, accumulated as source by destination.
    return np.bincount(
        (src * n + target[:, None]).ravel(), weights=weights.ravel(), minlength=n * n
    ).reshape(n, n)


def write(bank, ref, rows):
    n = len(bank["terms"])
    program = precompile()
    src, y, mask, features = local(ref)
    keys = np.zeros((*src.shape, 4))
    keys[:, :, :3] = np.log(features.clip(1e-30))
    weights = program.attend(keys, mask)
    matrices = [scatter(src, y, weights[:, :, h], n) for h in range(3)]
    # Association uses the original long-band factors as its bootstrap Q and K.
    q, k = np.split(bank["embedding"] @ bank["bands"][:, -128:], 2, axis=1)
    table = q @ k.T / 8
    association = np.zeros((n, n))
    past = np.concatenate(
        [
            np.lib.stride_tricks.sliding_window_view(np.pad(row, (64, 0)), 65)
            for row in rows
        ]
    )
    for chunk in np.array_split(past, 24):
        src, y = chunk[:, :64], chunk[:, 64]
        mask = (src != 0) & (y[:, None] != 0)
        scores = table[src, y[:, None]]
        keys = np.zeros((*src.shape, 4))
        keys[:, :, 3] = scores
        attention = program.attend(keys, mask)[:, :, 3]
        np.add.at(association, (src, y[:, None]), attention)
    return matrices + [association]
