"""Agglomerate words by information lost about their observed successors."""

from collections import Counter
from itertools import combinations
import numpy as np
from scipy.special import xlogy
from ex97b.dual import STOP
from corpus import words


def events(poems):
    for k, poem in enumerate(poems):
        for line in poem.splitlines():
            tokens = words(line)
            positions = [i for i, w in enumerate(tokens) if w not in STOP]
            for i, j in zip(positions, positions[1:]):
                yield k, tokens[i], tokens[i + 1], tokens[j], j - i


def arrays(train, held, cues, column):
    ids = {w: i for i, w in enumerate(cues)}
    labels = {
        w: j for j, w in enumerate(sorted({r[column] for r in train if r[1] in ids}))
    }
    counts = np.zeros((len(cues), len(labels) + 1))
    for r in train:
        if r[1] in ids:
            counts[ids[r[1]], labels[r[column]]] += 1
    data = np.array(
        [
            (k, ids[w], labels.get((a, b)[column - 2], len(labels)), lag)
            for k, w, a, b, lag in held
            if w in ids
        ]
    )
    return counts, data


def cost(counts):
    """Total empirical surprise in bits with an optimal distribution per row."""
    n = counts.sum(axis=-1)
    return (xlogy(n, n) - xlogy(counts, counts).sum(axis=-1)) / np.log(2)


def merge(counts, groups=8):
    if not 1 <= groups <= len(counts):
        raise ValueError("group count must lie between one and the number of cues")
    # Compute each possible pair's incremental cost once. Unaffected pairs keep their cost.
    rows = {i: r for i, r in enumerate(counts)}
    members = {i: [i] for i in rows}
    penalty = {}

    def register(a, b):
        penalty[a, b] = float(cost(rows[a] + rows[b]) - cost(rows[a]) - cost(rows[b]))

    for a, b in combinations(rows, 2):
        register(a, b)
    while len(rows) > groups:
        a, b = min(penalty, key=penalty.get)
        i = max(rows) + 1
        summed = rows.pop(a) + rows.pop(b)
        members[i] = members.pop(a) + members.pop(b)
        penalty = {k: x for k, x in penalty.items() if a not in k and b not in k}
        rows[i] = summed
        for j in rows:
            if j != i:
                register(j, i)
    out = np.empty(len(counts), int)
    for g, idx in enumerate(members.values()):
        out[idx] = g
    return out


def aggregate(counts, ids):
    sums = np.zeros((max(ids) + 1, counts.shape[1]))
    np.add.at(sums, ids, counts)
    return sums


def loss(counts, ids):
    return float(
        (cost(aggregate(counts, ids)).sum() - cost(counts).sum()) / counts.sum()
    )


def predict(counts, ids, data):
    sums = aggregate(counts, ids)
    prior = counts.sum(0) + 0.5
    prior /= prior.sum()
    p = (sums + 32 * prior) / (sums.sum(1, keepdims=True) + 32)
    return -np.log2(p[ids[data[:, 1]], data[:, 2]])


def interval(poems, gains):
    _, idx = np.unique(poems, return_inverse=True)
    totals = np.bincount(idx, weights=gains)
    n = np.bincount(idx)
    rng = np.random.default_rng(9798)
    draws = rng.integers(len(n), size=(4000, len(n)))
    return np.quantile(totals[draws].sum(1) / n[draws].sum(1), [0.025, 0.975]).tolist()


def compare(counts, data, arms, selected):
    losses = {key: predict(counts, g, data) for key, g in arms.items()}
    rng = np.random.default_rng(9799)
    shuffled = np.stack(
        [predict(counts, rng.permutation(arms[selected]), data) for _ in range(256)]
    )
    losses["shuffled"] = shuffled.mean(0)

    def panel(mask):
        chosen = losses[selected][mask]
        return dict(
            n=int(mask.sum()),
            poems=len(np.unique(data[mask, 0])),
            bits={k: float(v[mask].mean()) for k, v in losses.items()},
            limits={
                k: interval(data[mask, 0], v[mask] - chosen)
                for k, v in losses.items()
                if k != selected
            },
            random_better=int((shuffled[:, mask].mean(1) <= chosen.mean()).sum()),
        )

    return dict(
        training_loss={k: loss(counts, g) for k, g in arms.items()},
        all=panel(data[:, 3] > 0),
        delayed=panel(data[:, 3] > 1),
    )


PAIRINGS = {"sense": [0, 0, 1, 1], "tense": [0, 1, 0, 1], "cross": [0, 1, 1, 0]}
FOUR = ["hear", "heard", "see", "saw"]


def quartet(train, held, column):
    counts, data = arrays(train, held, FOUR, column)
    return dict(
        training=counts.sum(1).tolist(),
        held=np.bincount(data[:, 1], minlength=4).tolist(),
        loss={k: loss(counts, np.array(g)) for k, g in PAIRINGS.items()},
        bits={
            k: float(predict(counts, np.array(g), data).mean())
            for k, g in PAIRINGS.items()
        },
    )
