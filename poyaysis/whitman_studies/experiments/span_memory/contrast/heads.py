"""Find recurring frames among construction windows, then write online."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from ..memory import Memory

WIDTH = 5
TRIPLES = list(combinations(range(WIDTH), 3))


def addresses(row):
    for i, j, k in TRIPLES:
        if row[i] and row[j] and row[k]:
            yield (i, j, k, int(row[i]), int(row[j]), int(row[k]))


class Frames:
    def __init__(self, rows):
        # Reverse each history so position 0 is always the last visible word.
        windows = np.concatenate(
            [
                np.lib.stride_tricks.sliding_window_view(r, WIDTH + 1)
                for r in rows
                if len(r) > WIDTH
            ]
        )
        self.data = windows[windows[:, -1] != 0]
        self.index = defaultdict(list)
        for i, row in enumerate(self.data):
            for key in addresses(row[:-1][::-1]):
                self.index[key].append(i)

    def evidence(self, src):
        neighbors = set()
        for key in addresses(src):
            neighbors.update(self.index.get(key, ()))
        if len(neighbors) < 8:
            return None
        rows = self.data[sorted(neighbors)]
        match = rows[:, :-1][:, ::-1] == src
        _, ends = np.unique(rows[:, -1], return_inverse=True)
        count = np.bincount(ends)
        marginal = count / count.sum()
        shift = np.zeros(WIDTH)
        for i in range(WIDTH):
            conditional = np.bincount(ends[match[:, i]], minlength=len(count))
            supported = (conditional + 4 * marginal) / (conditional.sum() + 4)
            shift[i] = 0.5 * np.abs(supported - marginal).sum()
        return match.mean(0), shift


class Dual(Memory):
    span = WIDTH
    modes = (
        "adjacent",
        "uniform",
        "selective",
        "frame",
        "variation",
        "distinction",
        "both",
    )

    def __init__(self, model, bank, frames):
        self.frames = frames
        self.supported = 0
        self.eligible = 0
        super().__init__(model, bank)

    def attention(self, token):
        weights = super().attention(token)
        weights[3:] = weights[1]
        if not token or len(self.history) < WIDTH:
            return weights
        self.eligible += 1
        src = np.asarray(self.history[::-1])
        evidence = self.frames.evidence(src)
        if evidence is None:
            return weights
        self.supported += 1
        stable, shift = evidence
        variation = 1 - stable
        contrast = variation * shift
        for i, scores in enumerate([stable, variation, contrast], 3):
            scores = scores * (src != 0)
            if scores.sum() > 1e-10:
                weights[i] = scores / scores.sum()
        # Equivalent to averaging two independent memories by linearity.
        weights[6] = (weights[3] + weights[5]) / 2
        return weights
