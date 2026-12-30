"""Calculate a reply target from full stories and revise token-level drafts."""

import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
from scipy import sparse
from bridge import Bridge, Stream, WINDOW, unit

sys.path.append(str(Path(__file__).resolve().parent.parent))
from loop import attention, controller, difference, raw_stories, BUDGET, GAIN

SPAN = 24
TRAIN = 12000
WIDTH = 64
END = "<end>"
START = "<start>"


def words(text):
    return re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text.lower())


def render(row):
    return re.sub(r"\s+([.,!?;:])", r"\1", " ".join(row))


def segments(story):
    """Split at terminal punctuation, keeping all tokens and any final fragment."""
    return [
        row
        for piece in re.split(r'(?<=[.!?])\s+|(?<=[.!?]["”])\s+', story)
        if (row := words(piece))
    ]


def geometry(rows, index, joint):
    # Binary segment incidence, inverse document frequency, randomized SVD.
    ids = [[index[w] for w in set(row)] for row in rows]
    cols = np.concatenate(ids)
    x = sparse.csr_matrix(
        (np.ones(len(cols)), cols, np.cumsum([0] + list(map(len, ids)))),
        shape=(len(rows), len(index)),
    )
    idf = np.log((1 + len(rows)) / (1 + x.sum(axis=0).A1))
    a = x.multiply(idf).tocsr()
    if joint:
        bridge = Bridge(rows, index, a, WIDTH)
        return idf, bridge.embedding, bridge
    q = np.random.default_rng(117).normal(size=(len(index), WIDTH + 12))
    for _ in range(3):
        q = np.linalg.qr(a.T @ (a @ q), mode="reduced")[0]
    _, s, vt = np.linalg.svd(a @ q, full_matrices=False)
    embedding = unit((q @ vt[:WIDTH].T) * np.sqrt(s[:WIDTH]))
    return idf, embedding, None


def transitions(rows):
    counts = defaultdict(Counter)
    for row in rows:
        context = [START, START]
        for word in row + [END]:
            for n in (1, 2):
                counts[tuple(context[-n:])][word] += 1
            context.append(word)
    return counts


@dataclass
class Draft:
    row: list
    error: float


class Model:
    def __init__(self, stories, joint):
        rows = [row for story in stories for row in story]
        self.index = {
            w: i for i, w in enumerate(sorted({END} | set().union(*map(set, rows))))
        }
        self.idf, self.embedding, self.bridge = geometry(rows, self.index, joint)
        if joint:
            self.stream = Stream(stories, self.index, self.bridge.basis)
        self.banks = {}
        for key, counter in transitions(rows).items():
            if len(key) == 2 and counter.total() < 3:
                continue
            terms, freq = zip(*counter.most_common(256))
            self.banks[key] = (
                terms,
                self.embedding[[self.index[w] for w in terms]],
                np.log(freq),
                np.array([self.index[w] for w in terms]),
            )
        keys, values = [], []
        for story in stories:
            vectors = [self.observe(row) for row in story]
            for i in range(1, len(story)):
                keys.append(self.context(vectors[:i]))
                values.append(vectors[i])
        self.keys = np.array(keys)
        self.values = np.array(values)
        self.shuffle = np.random.default_rng(117).permutation(len(keys))

    def observe(self, row):
        ids = [self.index[w] for w in row if w in self.index]
        if not ids:
            return np.zeros(self.embedding.shape[1])
        v = self.embedding[ids]
        if self.bridge:
            v = v + 0.5 * self.bridge.binding(np.asarray(ids))
        return unit(attention(np.ones(1), np.log1p(self.idf[ids, None]) * 2, v, 0.0)[0])

    def context(self, turns):
        v = np.stack(turns[-4:])
        return unit(attention(np.array([0.8]), np.arange(len(v))[:, None], v, 0.0)[0])

    def project(self, state, order):
        scores = self.keys @ state
        # Retain corpus order at ties without sorting the whole bank.
        cutoff = np.partition(scores, -min(32, len(scores)))[-min(32, len(scores))]
        above = np.flatnonzero(scores > cutoff)
        top = np.r_[above, np.flatnonzero(scores == cutoff)[: 32 - len(above)]]
        values = self.values[order[top]]
        return unit(attention(12 * state, self.keys[top], values, 0.0)[0])

    def construct(self, query, draws, prefix, reader):
        row = [START, START]
        for u in draws:
            key = tuple(row[-2:])
            terms, keys, bias, ids = self.banks.get(key, self.banks[key[-1:]])
            # Attention over successor addresses. Sample the weights directly.
            logits = keys @ (4 * query) + bias
            if self.bridge:
                logits += 3 * (self.bridge.dest[ids] @ reader(prefix + row[2:]))
            cdf = np.exp(logits - logits.max()).cumsum()
            word = terms[np.searchsorted(cdf / cdf[-1], u, side="right")]
            if word == END:
                break
            row.append(word)
        return row[2:]

    def run(self, turns, target, draws, gain, ramp, prefix, reader):
        before = self.context(turns)
        planned = difference(self.context(turns + [target]), before)
        query = target.copy()
        drafts = []
        for sample in draws:
            row = self.construct(query, sample, prefix[-WINDOW:], reader)
            after = self.context(turns + [self.observe(row)])
            residual = difference(difference(after, before), planned)
            update, weights = controller(residual)
            drafts.append(Draft(row, float(np.linalg.norm(residual))))
            if weights[0] >= weights[1]:
                break
            query += ramp * target - gain * update
        return min(drafts, key=lambda d: d.error), drafts


def load(joint):
    stream = raw_stories()
    train = [segments(s) for s in islice(stream, TRAIN)]
    return Model(train, joint), stream


class Chat:
    def __init__(self, model):
        self.model = model
        self.history = []
        self.tokens = []
        self.rng = np.random.default_rng(117)

    def reply(self, text):
        m = self.model
        line = words(text)
        self.tokens = (self.tokens + line)[-WINDOW:]
        self.history.append(m.observe(line))
        self.history = self.history[-4:]
        target = m.project(m.context(self.history), np.arange(len(m.keys)))
        best, drafts = m.run(
            self.history,
            target,
            self.rng.random((BUDGET, SPAN)),
            GAIN,
            0.0,
            self.tokens,
            m.stream.prediction,
        )
        self.tokens = (self.tokens + best.row)[-WINDOW:]
        self.history.append(m.observe(best.row))
        return best, drafts
