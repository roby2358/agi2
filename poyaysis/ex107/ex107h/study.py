"""Contrast near and distant block transitions while holding story membership fixed."""

import numpy as np
from scipy.sparse import csr_matrix


def presence(words, content):
    row, pos = np.nonzero(content[words])
    matrix = csr_matrix(
        (np.ones(len(row), np.float32), (row, words[row, pos])),
        shape=(len(words), len(content)),
    )
    matrix.data.fill(1)
    return matrix


def lift(blocks, content, distance):
    left = presence(blocks[:, :-distance].reshape(-1, 6), content)
    right = presence(blocks[:, distance:].reshape(-1, 6), content)
    counts = (left.T @ right).toarray()
    expected = np.outer(left.sum(0), right.sum(0)) / left.shape[0]
    return np.log((counts / expected.clip(1e-12)).clip(1)) * (counts / (counts + 5))


def unique(block, content):
    # Map repeated or noncontent words to the placeholder to retain a fixed shape.
    words = np.sort(block, axis=-1)
    repeated = np.diff(words, axis=-1, prepend=0) == 0
    return np.where(content[words] & ~repeated, words, 0)


def score(bank):
    content = bank["content"]
    blocks = bank["train"].reshape(-1, 6, 6)
    left = unique(bank["x"][:, -6:], content)[:, None, :, None]
    right = unique(bank["y"][:, :, :6], content)[:, :, None, :]
    near = lift(blocks, content, 1)[left, right]
    far = lift(blocks, content, 3)[left, right]
    known = (left != 0) & (right != 0)
    distinct = known & (left != right)

    def average(weight, valid):
        return (weight * valid).sum((-1, -2), dtype=np.float64) / valid.sum(
            (-1, -2)
        ).clip(1)

    adjacent = average(near, distinct)
    distant = average(far, distinct)
    return dict(
        local_excess=adjacent - distant,
        adjacent=adjacent,
        distant=distant,
        including_identity=average(near, known),
    )
