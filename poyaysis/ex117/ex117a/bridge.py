"""Joint factorization of segment, adjacency, directed-lag and shared-context evidence."""

import numpy as np
from scipy import sparse


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def relations(rows, index):
    encoded = [[index[w] for w in row] for row in rows]
    flat = np.concatenate(encoded)
    ends = np.repeat(np.cumsum(list(map(len, encoded))), list(map(len, encoded)))
    remaining = ends - np.arange(1, len(flat) + 1)
    for lag in range(1, 6):
        i = np.flatnonzero(remaining >= lag)
        m = sparse.csr_matrix(
            (np.ones(len(i)), (flat[i], flat[i + lag])), shape=(len(index),) * 2
        )
        r, c = m.nonzero()
        expected = m.sum(axis=1).A1[r] * m.sum(axis=0).A1[c] / max(1, len(i))
        count = m.data
        m.data = np.maximum(0, np.log(count / expected)) * count / (count + 5)
        # Keep explicit zeros to distinguish an observed nonpositive lift from absence.
        yield m


def joint(a, matrices, width, include_compatibility):
    """Apply the stacked Gram operator without materializing the compatibility matrix."""
    r = sparse.vstack(matrices, format="csr")
    norm = np.sqrt(r.power(2).sum(axis=0).A1)
    normalized = r.multiply(1 / np.maximum(norm, 1e-10)).tocsr()

    def compat(x):
        return normalized.T @ (normalized @ x)

    def scale(x):
        return x / max(1e-10, sparse.linalg.norm(x))

    adjacent = scale(matrices[0])
    wide = scale(r[matrices[0].shape[0] :])
    incidence = scale(a)
    # Estimate ||C||_F with independent unit-variance probes.
    probe = np.random.default_rng(23).normal(size=(a.shape[1], 16))
    energy = max(1e-10, np.square(compat(probe)).sum() / 16)

    def gram(x):
        return (
            incidence.T @ (incidence @ x)
            + adjacent.T @ (adjacent @ x)
            + wide.T @ (wide @ x)
            + (compat(compat(x)) / energy if include_compatibility else 0)
        )

    q = np.random.default_rng(117).normal(size=(a.shape[1], width + 12))
    for _ in range(4):
        q = np.linalg.qr(gram(q), mode="reduced")[0]
    vals, v = np.linalg.eigh(q.T @ gram(q))
    basis = q @ v[:, ::-1][:, :width]
    embedding = unit(basis * np.maximum(vals[::-1][:width], 0) ** 0.25)
    return embedding, basis


class Bridge:
    def __init__(self, rows, index, a, width):
        self.index = index
        self.matrices = list(relations(rows, index))
        self.incidence = a
        self.embedding, self.basis = joint(a, self.matrices, width, True)
        self.set_basis(self.basis)

    def set_basis(self, basis):
        self.basis = basis
        self.sources = np.stack([unit(m @ self.basis) for m in self.matrices])
        self.dest = unit(self.basis)

    def prediction(self, history):
        total = np.zeros(self.dest.shape[1])
        for lag, w in enumerate(reversed(history[-5:])):
            if w in self.index:
                total += self.sources[lag, self.index[w]]
        return unit(total)

    def binding(self, ids):
        # Match the actual destination with the relation projected from each earlier position.
        out = np.zeros_like(self.dest[ids])
        for lag in range(1, min(len(ids), 6)):
            out[lag:] += self.sources[lag - 1, ids[:-lag]]
        return unit(unit(out) * self.dest[ids])


WINDOW = 64
BANDS = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 16), (17, 32), (33, WINDOW))


def continuous_sources(stories, index, basis):
    """Pool counts by distance across complete stories. Never cross a story end."""
    encoded = [
        np.array([index[w] for row in story for w in row], dtype=np.int32)
        for story in stories
    ]
    flat = np.concatenate(encoded)
    lengths = list(map(len, encoded))
    remaining = np.repeat(np.cumsum(lengths), lengths) - np.arange(1, len(flat) + 1)
    size = len(index)
    for lo, hi in BANDS:
        counts = np.zeros((size, size), dtype=np.int32)
        for lag in range(lo, hi + 1):
            i = np.flatnonzero(remaining >= lag)
            np.add.at(counts, (flat[i], flat[i + lag]), 1)
        # Project in blocks so the lift matrix need not also be stored.
        totals = counts.sum(axis=0)
        base = totals / max(1, totals.sum())
        projected = np.zeros_like(basis)
        for start in range(0, size, 256):
            block = counts[start : start + 256]
            r, c = block.nonzero()
            n = block[r, c].astype(float)
            expected = block.sum(axis=1)[r] * base[c]
            lift = np.maximum(0, np.log(n / expected)) * n / (n + 5)
            projected[start : start + len(block)] = (
                sparse.csr_matrix((lift, (r, c)), shape=block.shape) @ basis
            )
        del counts, block
        yield unit(projected)


class Stream:
    """A rolling token history, without boundary markers or speaker tags."""

    def __init__(self, stories, index, basis):
        self.index = index
        self.sources = list(continuous_sources(stories, index, basis))

    def prediction(self, history):
        tail = history[-WINDOW:][::-1]
        votes = []
        for (lo, hi), source in zip(BANDS, self.sources, strict=True):
            if lo > len(tail):
                break
            ids = [self.index[w] for w in tail[lo - 1 : hi] if w in self.index]
            if ids:
                votes.append(source[ids].mean(axis=0))
        return unit(sum(votes, np.zeros(self.sources[0].shape[1])))
