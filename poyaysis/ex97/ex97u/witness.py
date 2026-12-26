"""A compiled cross-attention read from two external event slots."""

import numpy as np
from scipy.special import softmax
from attention_factor import factor
from memory import PEOPLE, codec, e, X

NAMES = sum(PEOPLE, ())
OUTSIDE = (
    "child",
    "son",
    "daughter",
    "man",
    "woman",
    "captain",
    "lover",
    "friend",
    "hunter",
    "walt",
)


def embeddings(names):
    return e.model["embed"][[codec.ids[w] for w in names]].astype(float)


def compile_head(names=NAMES):
    # Odds 19:1 against each nonmatching key. Mask to the available events at use.
    p = 18 * np.eye(len(names)) + 1
    p /= p.sum(1, keepdims=True)
    q, k = factor(p)
    inverse = np.linalg.pinv(embeddings(names))
    return inverse @ q, inverse @ k


def attention(head, queries, keys):
    wq, wk = head
    q = embeddings(queries) @ wq
    k = embeddings(keys) @ wk
    return softmax(q @ k.T / np.sqrt(q.shape[1]), axis=1)


def values(actions):
    return X[[codec.ids[w.split()[-1]] for w in actions]]


def delta(weights, actions):
    return 2 * X @ (weights @ values(actions))
