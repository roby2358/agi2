"""Update an occurrence without changing the stored word vector."""

import numpy as np
from scipy import sparse


def windows(seqs, width):
    return np.concatenate(
        [
            np.lib.stride_tricks.sliding_window_view(s, width)
            for s in seqs
            if len(s) >= width
        ]
    )


def successors(rows, emb):
    # Preserve placeholders in the denominator. Their vectors are zero.
    sums = np.zeros_like(emb)
    np.add.at(sums, rows[:, 0], emb[rows[:, 1]])
    return sums / np.bincount(rows[:, 0], minlength=len(emb)).clip(1)[:, None]


def update(seqs, emb, prior, prefix, lag):
    rows = windows(seqs, lag + 2)
    size = len(emb)
    a, b, c = rows[:, 0], rows[:, -2], rows[:, -1]
    keys, rev, n = np.unique(a * size + b, return_inverse=True, return_counts=True)
    outcomes = sparse.csr_matrix((np.ones(len(c)), (rev, c)), shape=(len(keys), size))
    left, right = prefix[:, -lag - 1], prefix[:, -1]
    query = left * size + right
    pos = np.searchsorted(keys, query).clip(max=len(keys) - 1)
    valid = (keys[pos] == query) & (left != 0) & (right != 0)
    count = n[pos[valid], None]
    delta = np.zeros((len(prefix), emb.shape[1]))
    delta[valid] = (outcomes[pos[valid]] @ emb - count * prior[right[valid]]) / (
        count + 8
    )
    return delta


def donors(seqs, prefix):
    # Draw independent construction prefixes by final ID, without using answers.
    bank = windows(seqs, 8)
    rng = np.random.default_rng(100)
    result = np.zeros_like(prefix)
    for token in np.unique(prefix[:, -1]):
        pool = np.flatnonzero(bank[:, -1] == token)
        mask = prefix[:, -1] == token
        if not len(pool):
            raise ValueError("no eligible donor")
        result[mask] = bank[rng.choice(pool, mask.sum())]
    return result


def make_updates(seqs, embedding, prefix):
    emb = embedding.copy()
    emb[0] = 0
    prior = successors(windows(seqs, 2), emb)
    total = np.zeros((len(prefix), emb.shape[1]))
    for lag in range(1, 8):
        total += update(seqs, emb, prior, prefix, lag)
        if lag == 1:
            local = total.copy()
    return {"previous": local, "seven": total / 7}
