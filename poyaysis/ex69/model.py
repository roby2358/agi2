"""Compile positional word constraints into bit sets. No third-party dependencies."""

import re
from collections import defaultdict
from itertools import combinations, product

ANIMALS = ["fox", "cat", "rabbit", "wolf", "dog", "deer", "bear", "mouse"]
MOVES = {"jumped": "over", "ducked": "under"}
QUERIES = ("above", "below")

TARGET = 17
END = "<end>"


def words(text):
    return re.findall(r"[\w']+|[^\w\s]", text.lower())


def corpus():
    for adj, color, a, verb, other, b, q in product(
        ("quick", "small", "young"),
        ("brown", "red", "black"),
        ANIMALS,
        MOVES,
        ("lazy", "quiet", "little"),
        ANIMALS,
        QUERIES,
    ):
        if a == b:
            continue
        answer = a if (verb == "jumped") == (q == "above") else b
        yield tuple(
            f"the {adj} {color} {a} {verb} {MOVES[verb]} the {other} {b} . moments later the animal {q} was the {answer} .".split()
        )


def held(row):
    return abs(ANIMALS.index(row[3]) - ANIMALS.index(row[8])) == 4


def key(row, fields):
    return tuple(row[i] for i in fields)


def learn(train):
    # Search for a small context predicting an exact earlier copy.
    # A cue may not itself be the copied slot. Require evidence across values.
    for width in range(4):
        valid = []
        for fields in combinations(range(TARGET), width):
            groups = defaultdict(list)
            for row in train:
                groups[key(row, fields)].append(row)
            rules = {}
            for k, group in groups.items():
                possible = [
                    j
                    for j in range(TARGET)
                    if j not in fields and group[0][j] == group[0][TARGET]
                ]
                if len({r[TARGET] for r in group}) < 2:
                    break
                matches = [j for j in possible if all(r[j] == r[TARGET] for r in group)]
                if len(matches) != 1:
                    break
                rules[k] = matches[0]
            else:
                valid.append((fields, rules))
        if valid:
            return valid
    raise ValueError("No supported copy rule")


def expand(train, selection):
    fields, rules = selection
    columns = [sorted(set(c)) for c in zip(*train)]
    pairs = sorted({r[4:6] for r in train})
    for adj, color, a, (v, p), other, b, q in product(
        columns[1], columns[2], columns[3], pairs, columns[7], columns[8], columns[14]
    ):
        if a == b:
            continue
        row = list(train[0])
        row[1:6] = adj, color, a, v, p
        row[7:9] = other, b
        row[14] = q
        row[TARGET] = row[rules[key(row, fields)]]
        yield tuple(row)


class Index:
    def __init__(self, rows):
        self.masks = []
        self.total = 0
        for row in rows:
            if not self.masks:
                self.masks = [{} for _ in row]
            assert len(row) == len(self.masks)
            bit = 1 << self.total
            for mask, w in zip(self.masks, row):
                mask[w] = mask.get(w, 0) | bit
            self.total += 1
        self.all = (1 << self.total) - 1

    def step(self, state, i, w):
        return state & self.masks[i].get(w, 0) if i < len(self.masks) else 0

    def counts(self, state, i):
        if not state:
            return {}
        if i == len(self.masks):
            return {END: state.bit_count()}
        return {
            w: n for w, m in self.masks[i].items() if (n := (state & m).bit_count())
        }

    def trace(self, prefix):
        s = self.all
        yield s
        for i, w in enumerate(prefix):
            s = self.step(s, i, w)
            yield s


def build():
    train = [r for r in corpus() if not held(r)]
    rules = learn(train)
    return train, rules, Index(expand(train, rules[0]))
