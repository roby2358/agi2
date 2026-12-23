"""Bounded window search and compiled features."""

import os
import sys
import ctypes
from functools import cache
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ex67.spans import extract, randomize
from ex60.block import base

TOK, X, *_ = base()
GRAM = np.ascontiguousarray(X @ X.T, dtype="d")
BASE = 1 + X.shape[1]
WIDTHS = range(1, 6)


@cache
def kernel():
    fn = ctypes.CDLL(str(HERE / "cache/kernel.so")).head
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int] * 4 + [integer, integer, real, integer, real, real]
    fn.restype = None
    return fn


class Batch:
    def __init__(self, rows):
        self.rows = rows
        lengths = [len(s) - 1 for _, s in rows]
        self.start = np.cumsum([0, *lengths[:-1]])
        self.pos = np.concatenate([np.arange(n, dtype="i") for n in lengths])
        self.ids = np.concatenate([s[:-1] for _, s in rows]).astype("i")
        self.y = np.concatenate([s[1:] for _, s in rows])
        self.z = np.column_stack((np.ones(len(self.y)), X[self.ids]))

    def features(self, heads):
        if not heads:
            return self.z
        if self.ids.min() < 0 or self.ids.max() >= len(X):
            raise ValueError("Token outside vocabulary")
        fn = kernel()
        out = np.empty((len(heads), len(self.y)))
        for a, h in zip(out, heads):
            c = np.array(h["coef"], dtype="d")
            source = np.array(h["source"], dtype="i")
            if source.shape != (16,) or source.min() < 0 or source.max() >= len(X):
                raise ValueError("Invalid source passage")
            if (
                h["n"] not in WIDTHS
                or c.ndim != 2
                or c.shape[0] != 17 - h["n"]
                or not 1 <= c.shape[1] <= 16
            ):
                raise ValueError("Invalid head dimensions")
            fn(
                len(a),
                len(X),
                h["n"],
                c.shape[1],
                self.ids,
                self.pos,
                GRAM,
                source,
                c,
                a,
            )
        return np.column_stack((self.z, out.T))

    def windows(self, rng):
        meta = []
        for start, (row, s) in zip(self.start, self.rows):
            for q, chunk in enumerate(np.array_split(np.arange(len(s)), 4)):
                if len(chunk) < 16:
                    continue
                j = int(rng.integers(chunk[0], chunk[-1] - 14))
                meta.append((row, q, j, int(start + j)))
        return meta


def moments(z, y):
    b = np.zeros((len(X), z.shape[1]))
    np.add.at(b, y, z)
    return z.T @ z, b.T.copy()


def solve(stats):
    g, b = stats
    reg = g + np.eye(len(g))
    reg[0, 0] -= 1
    return np.linalg.solve(reg, b)


def errors(z, y, w):
    correct = np.einsum("ij,ij->i", z, w.T[y])
    return 1 + np.einsum("ij,ij->i", z @ (w @ w.T), z) - 2 * correct


def select(train, val, size, count):
    # Evaluate squared errors from sufficient statistics, avoiding 2,048 logits per trial.
    g, b = train
    v, h = val
    bb = b @ b.T
    bh = b @ h.T
    active = list(range(size))

    def loss(slots):
        columns = list(range(BASE)) + [BASE + i for i in slots]
        idx = np.ix_(columns, columns)
        reg = g[idx] + np.eye(BASE + len(slots))
        reg[0, 0] -= 1
        a = np.linalg.inv(reg)
        return float(
            1
            + (np.sum(v[idx] * (a @ bb[idx] @ a.T)) - 2 * np.sum(a * bh[idx])) / v[0, 0]
        )

    initial = best = loss(active)
    picks = active
    trials = 0
    for j in range(size, size + count):
        for i in range(size) if size == 12 else [size]:
            option = active[:i] + [j] + active[i + 1 :]
            value = loss(option)
            trials += 1
            if value < best - 1e-12:
                best, picks = value, option
    return picks, initial, best, trials


def cross(a, b):
    dots = GRAM[a[:, None], b[None, :]]
    return np.prod(dots, axis=2)


def spans(ids, n):
    return np.lib.stride_tricks.sliding_window_view(ids, n, axis=-1).reshape(-1, n)


def novelty(windows, heads, n):
    group = [h for h in heads if h["n"] == n]
    if not group:
        return np.ones(len(windows)), 0
    from scipy.linalg import block_diag

    src = spans(np.array([h["source"] for h in group]), n)
    c = block_diag(*(np.array(h["coef"]) for h in group))
    g = c.T @ cross(src, src) @ c
    w, u = np.linalg.eigh(g)
    keep = w > w[-1] * 1e-10
    basis = c @ (u[:, keep] / np.sqrt(w[keep]))
    a = spans(windows, n)
    z = cross(a, src) @ basis
    norm = np.prod(GRAM[a, a], axis=1)
    residual = np.zeros(len(norm))
    live = norm > 0
    residual[live] = 1 - (z[live] ** 2).sum(1) / norm[live]
    return np.clip(residual, 0, 1).reshape(len(windows), -1).mean(1), int(keep.sum())


def propose(batch, heads, loss, mode, seed, rnd):
    rng = np.random.default_rng([seed, rnd])
    meta = batch.windows(rng)
    starts = np.array([m[-1] for m in meta])
    # The last input token of a final window may itself be the last story token.
    by_id = dict(batch.rows)
    windows = np.stack([by_id[row][j : j + 16] for row, q, j, _ in meta])
    surprise = loss[starts[:, None] + np.arange(15)].mean(1)
    candidates = []
    details = []
    shared = np.random.default_rng([seed, rnd, 70]).permutation(len(meta))[:2]
    for n in WIDTHS:
        scores = surprise
        rank = None
        if mode == "geometric":
            scores, rank = novelty(windows, heads, n)
        elif mode in ("uniform", "shared"):
            scores = np.ones(len(meta))
        order = rng.permutation(len(meta))
        chosen = order[np.argsort(-scores[order], kind="stable")[:2]]
        if mode == "shared":
            chosen = shared
        details.append(
            [
                n,
                rank,
                float(scores.min()),
                float(scores.max()),
                int((scores < 1e-9).sum()),
            ]
        )
        for i in chosen:
            row, q, j, _ = meta[i]
            ids = windows[i]
            result = extract(GRAM[np.ix_(ids, ids)], n)
            if result is None:
                continue
            err, c = result
            candidates.append(
                {
                    "n": n,
                    "row": row,
                    "quarter": q,
                    "offset": j,
                    "born": rnd,
                    "error": float(err),
                    "coef": c.tolist(),
                    "source": ids.tolist(),
                }
            )
    return candidates, {"windows": len(meta), "signals": details}


def randomized(specs, seed):
    return randomize(X, specs, seed)
