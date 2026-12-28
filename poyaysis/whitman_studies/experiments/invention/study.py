"""Sequential tests of probability assigned to words outside the prefix."""

import hashlib
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

from compiler import MODEL, counts, encode, split
from model import ROUTED, Model, cases, combine

ROOT = Path(__file__).parent


class Trial:
    def __init__(self, bank, train):
        self.model = Model(bank)
        self.bank = bank

        self.edges = {}
        for row in train:
            for a, b, c in zip(row, row[1:], row[2:]):
                if a and b and c:
                    self.edges.setdefault((a, b), []).append(c)

        c = counts(train, len(bank["terms"]), 1)
        self.bigram = c + 32 * bank["prior"]
        self.bigram[:, 0] = 0

        q, k = np.split(bank["embedding"] @ bank["bands"][:, -128:], 2, axis=1)
        self.topic = (q @ k.T / 8).astype("f")

    def predictions(self, x):
        base, reads = self.model.inspect(x)
        p = combine(base, reads, ROUTED)
        yield p
        yield combine(base, reads, ROUTED / 2)

        flat = base**0.6
        smooth = combine(flat / flat.sum(), reads, ROUTED)
        yield smooth

        seen = np.unique(x)

        def invent(scores):
            scores = scores.copy()

            scores[seen] = 0
            scores *= (1 - p[seen].sum()) / scores.sum()
            scores[seen] = p[seen]
            return scores

        yield invent(flat)

        prior = self.bank["prior"]
        mild = flat * prior**0.4
        yield invent(mild)

        context = x[-64:-4]
        lift = self.topic[context].mean(0) if len(context) else 0
        long_read = invent(flat * np.exp(lift))
        yield long_read

        content = np.unique(context[context > 100])
        theme = self.topic[content].mean(0) if len(content) else 0
        yield invent(flat * np.exp(theme))

        bigram = self.bigram[x[-1]]
        local = invent(bigram)
        yield local

        both = 0.5 * (long_read + local)
        yield both

        suffix = self.edges.get(tuple(x[-2:]), [])
        votes = np.bincount(suffix, minlength=len(p)).astype(float)
        votes[x] = 0
        votes[0] = 0
        weight = votes.sum() / (votes.sum() + 32)
        suffix_mix = (1 - weight) * both + weight * invent(votes) if weight else both
        yield suffix_mix

        cap = min(0.25, weight)
        yield (1 - cap) * both + cap * invent(votes) if cap else both


def study(path, mode):
    step = 10 if mode == "held" else int(mode)
    if not 1 <= step <= 10:
        raise ValueError("Use 1..10 or held")
    with np.load(MODEL) as data:
        bank = dict(data)
    assert bank["digest"] == hashlib.sha256(path.read_bytes()).hexdigest()
    rows, held = split(path)
    train = encode(rows[len(held) :], bank["terms"])
    test = encode(held if mode == "held" else rows[: len(held)], bank["terms"])
    trial = Trial(bank, train)
    totals = np.zeros((step + 1, 8))
    n = new = rare = 0
    for x, y in cases(test):
        seen = np.unique(x)
        fresh = y not in seen
        tail = fresh and y > 100
        n += 1
        new += fresh
        rare += tail
        for i, p in enumerate(islice(trial.predictions(x), step + 1)):
            if i == 0:
                original = p
            if i >= 3:
                assert np.max(np.abs(p[seen] - original[seen])) < 1e-12
            if p[0] or p.min() < 0 or abs(p.sum() - 1) > 1e-7:
                raise ValueError("invalid distribution")
            loss = -np.log2(p[y])
            rank = (p > p[y]).sum()
            conditional = loss + np.log2(p.sum() - p[seen].sum()) if fresh else 0
            totals[i] += [
                loss,
                loss * fresh,
                loss * (not fresh),
                conditional,
                fresh * (rank < 32),
                tail * (rank < 32),
                conditional * tail,
                (not fresh) * (rank < 32),
            ]
        assert i == step
    result = totals / [n, new, n - new, new, new, rare, rare, n - new]
    columns = [
        "all",
        "new",
        "repeat",
        "given_new",
        "new32",
        "tail32",
        "tail_given_new",
        "repeat32",
    ]
    print(n, new, rare, *columns)
    print(np.round(result, 4))
    report = {
        "counts": [n, new, int(rare)],
        "scores": [dict(zip(columns, row)) for row in result],
    }
    (ROOT / ("evaluation.json" if mode == "held" else "development.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    study(Path(sys.argv[1]), sys.argv[2])
