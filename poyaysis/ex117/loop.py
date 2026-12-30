"""Calculated cross-attention over token, goal, transition and control banks."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from itertools import islice
import re

import numpy as np

SOURCE = Path(__file__).resolve().parents[2] / "samples/data00.json"
THEMES = ("water", "food")
SEEDS = (
    set("water sea ocean river swim".split()),
    set("food eat hungry dinner cake".split()),
)
WINDOW = 16
SPAN = 12
BUDGET = 4
TOL = 0.22
SHARPNESS = 5.0
GAIN = 1.6
ZERO = np.zeros((BUDGET, 2))
TARGETS = 0.8 * np.eye(2)


def attention(q, k, v, bias):
    """Single query. The temperature is folded into q. Return the read and weights."""
    logits = k @ q + bias
    w = np.exp(logits - logits.max())
    w /= w.sum()
    return w @ v, w


def read(features):
    """One head per theme. Reuse for the before and after readings."""
    recent = features[-WINDOW:]
    return np.array(
        [
            attention(np.array([SHARPNESS]), col[:, None], col, 0.0)[0]
            for col in recent.T
        ]
    )


def blocked_by_history(features, goal):
    """Can even arbitrary new values in [0,1] clear the competing coordinate?"""
    old = features[-(WINDOW - SPAN) :, 1 - goal]
    floor = np.clip(TOL - 1 / SHARPNESS, 0, 1)

    def margin(v):
        return (v - TOL) * np.exp(SHARPNESS * v)

    return bool(margin(old).sum() + SPAN * margin(floor) > 0)


def difference(left, right):
    # Two signed slots. Equal logits give exactly half the mass to each.
    return attention(
        np.ones(1), np.zeros((2, 1)), np.stack((2 * left, -2 * right)), 0.0
    )[0]


def project(before, goal):
    values = np.array([[1.5, -0.5], [-0.5, 1.5]]) @ TARGETS
    target, _ = attention(np.eye(2)[goal] * np.log(3), np.eye(2), values, 0.0)
    return difference(target, before)


def controller(residual):
    """The winning address selects retry or commit. The payload carries correction."""
    energy = residual @ residual
    return attention(
        np.array([energy, 1.0]),
        np.array([[0.0, TOL**2], [1.0, 0.0]]),
        np.stack((np.zeros_like(residual), residual)),
        0.0,
    )


def tokens(story):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[.!?]", story.lower())


def raw_stories():
    decoder = json.JSONDecoder()
    buf = ""
    with SOURCE.open() as f:
        while chunk := f.read(1 << 20):
            buf += chunk
            pos = 0
            while True:
                start = buf.find("{", pos)
                if start < 0:
                    buf = ""
                    break
                try:
                    record, pos = decoder.raw_decode(buf, start)
                except json.JSONDecodeError:
                    buf = buf[start:]
                    break
                yield record["story"]


def stories():
    return map(tokens, raw_stories())


def compile_evidence(rows, size, seeds, stops):
    """Shrunk positive log lift of sentence co-occurrence with each seed set."""
    table = np.zeros((size, 3))
    totals = np.zeros(3)
    for row in rows:
        words = set()
        for word in row + [stops[0]]:
            if word not in stops:
                words.add(word)
                continue
            if words:
                vote = np.array([1, bool(words & seeds[0]), bool(words & seeds[1])])
                table[list(words)] += vote
                totals += vote
            words.clear()
    n, hits = table[:, :1], table[:, 1:]
    expected = n * totals[1:] / totals[0]
    strength = np.log((hits + 2) / (expected + 2)) * hits / (hits + 5)
    strength[0] = 0
    return np.clip(strength / 2.5, 0, 1)


def compile_transitions(rows, banned):
    counts = defaultdict(Counter)
    for row in rows:
        for j, token in enumerate(row):
            if token in banned:
                continue
            for length in range(min(j, 2) + 1):
                counts[tuple(row[j - length : j])][token] += 1
    banks = {}
    for key, counter in counts.items():
        if key and counter.total() < 6:
            continue
        ids, freq = zip(*counter.most_common(64))
        banks[key] = np.array(ids), np.log(freq)
    return banks


@dataclass
class Attempt:
    words: list
    after: np.ndarray
    residual: np.ndarray
    control: np.ndarray
    retry: bool

    @property
    def error(self):
        return float(np.linalg.norm(self.residual))


class Writer:
    def __init__(self, stories):
        vocab = Counter(w for row in stories for w in row)
        self.terms = ["?unk"] + [w for w, _ in vocab.most_common(2048)]
        self.index = {w: i for i, w in enumerate(self.terms)}
        rows = [self.encode(row) for row in stories]
        seeds = [{self.index[w] for w in s} for s in SEEDS]
        self.features = compile_evidence(
            rows, len(self.terms), seeds, self.encode(".!?")
        )
        self.banks = compile_transitions(rows, {0}.union(*seeds))

    def encode(self, words):
        return [self.index.get(w, 0) for w in words]

    def construct(self, prefix, control, draws):
        context = prefix[-2:]
        for u in draws:
            key = tuple(context[-2:])
            while key not in self.banks:
                key = key[1:]
            ids, bias = self.banks[key]
            # One-hot values in local address space. Read = categorical law.
            law, _ = attention(3 * control, self.features[ids], np.eye(len(ids)), bias)
            idx = min(np.searchsorted(law.cumsum(), u), len(ids) - 1)
            context.append(int(ids[idx]))
        return context[-len(draws) :]

    def run(self, prefix, goal, draws, gain, stop, offsets):
        before = read(self.features[prefix])
        delta = project(before, goal)
        control = delta.copy()
        attempts = []
        for sample, offset in zip(draws, offsets, strict=True):
            query = control + offset
            draft = self.construct(prefix, query, sample)
            after = read(self.features[prefix + draft])
            actual = difference(after, before)
            residual = difference(actual, delta)
            update, weights = controller(residual)
            retry = bool(weights[1] > weights[0])
            attempts.append(Attempt(draft, after, residual, query, retry))
            if stop and not retry:
                break
            if retry:
                control -= gain * update
        return min(attempts, key=lambda a: a.error), attempts


def load():
    stream = stories()
    train = list(islice(stream, 12000))
    return Writer(train), [row[:24] for row in islice(stream, 256) if len(row) >= 24]
