"""Look for latent directed bridges absent from both passages."""

import numpy as np
from scipy.sparse import csr_matrix


def links(rows, content):
    size = len(content)
    counts = np.zeros(size * size, np.int32)
    for lag in range(1, 9):
        keys = rows[:, :-lag].astype(np.int32) * size + rows[:, lag:]
        counts += np.bincount(keys.ravel(), minlength=size * size).astype(np.int32)
    c = counts.reshape(size, size).astype(np.float32)
    c[~content, :] = 0
    c[:, ~content] = 0
    expected = np.outer(c.sum(1), c.sum(0)) / max(1, c.sum())
    weights = np.log((c / expected.clip(1e-12)).clip(1)) * (c / (c + 5))
    np.fill_diagonal(weights, 0)
    return weights


def cosine(a, b):
    product = np.einsum("ij,ij->i", a, b)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return product / np.where(denom == 0, 1, denom)


def frequency(tokens, size):
    rows = np.repeat(np.arange(len(tokens)), tokens.shape[1])
    return csr_matrix(
        (np.ones(len(rows)), (rows, tokens.ravel())), shape=(len(tokens), size)
    )


def paths(left, right, forward, backward, observed):
    a = frequency(left, len(forward)) @ forward
    b = frequency(right, len(backward)) @ backward
    full = cosine(a, b)
    ix = np.arange(len(left))[:, None]
    for visible in observed:
        a[ix, visible] = 0
        b[ix, visible] = 0
    return cosine(a, b), full


def score(bank):
    content = bank["content"]
    forward = links(bank["train"], content)
    backward = np.ascontiguousarray(forward.T)
    y = bank["y"]
    x = np.repeat(bank["x"], y.shape[1], axis=0)
    answers = y.reshape(-1, y.shape[-1])
    masked, full, reverse, direct, disjoint = np.empty((5, len(x)))
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        a, b = x[sl], answers[sl]
        masked[sl], full[sl] = paths(a, b, forward, backward, (a, b))
        reverse[sl], _ = paths(a, b, backward, forward, (a, b))
        common = a[:, :, None] == b[:, None, :]
        only_a = np.where(common.any(2), 0, a)
        only_b = np.where(common.any(1), 0, b)
        disjoint[sl], _ = paths(only_a, only_b, forward, backward, (a, b))
        pairs = content[a].sum(1) * content[b].sum(1)
        direct[sl] = forward[a[:, :, None], b[:, None, :]].sum(
            (1, 2), dtype=np.float64
        ) / pairs.clip(1)
    return {
        key: v.reshape(y.shape[:2])
        for key, v in dict(
            hidden=masked, full=full, reverse=reverse, direct=direct, disjoint=disjoint
        ).items()
    }
