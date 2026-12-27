"""Whole-word Whitman topics from the ex97 training split."""

from collections import Counter
import numpy as np
from corpus import words, split
from compile_model import basis
from model import HEAD_WIDTH

LIMIT = 2048
V = LIMIT + 1
UNKNOWN = 0


def tokenize(poems):
    rows = [words(p) for p in poems]
    freq = Counter(w for row in rows for w in row)
    vocab = {w: i for i, (w, _) in enumerate(freq.most_common(LIMIT), 1)}
    seqs = [np.array([vocab.get(w, UNKNOWN) for w in row], dtype=int) for row in rows]
    return freq, vocab, seqs


def counts(seqs, radius):
    a = np.zeros(V * V)
    for lag in range(1, radius + 1):
        ids = np.concatenate([s[:-lag] * V + s[lag:] for s in seqs])
        a += np.bincount(ids, minlength=V * V)
    return a.reshape(V, V)


def topics(seqs):
    # Match ex97's distance weighting and smoothed context prior.
    a = np.zeros(V * V)
    for lag in range(2, 17):
        ids = np.concatenate([s[:-lag] * V + s[lag:] for s in seqs])
        a += np.bincount(ids, minlength=V * V) / lag
    c = a.reshape(V, V)
    c = c + c.T
    prior = np.bincount(np.concatenate(seqs), minlength=V) + 0.01
    prior /= prior.sum()
    ppmi = np.maximum(0, np.log((c + 1e-9) / (c.sum(1, keepdims=True) * prior + 1e-8)))
    vectors = basis(ppmi, HEAD_WIDTH)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def build():
    freq, vocab, seqs = tokenize(split()[0])
    return freq, vocab, seqs, topics(seqs)
