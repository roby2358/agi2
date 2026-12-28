"""Compile smoothed conditional word distributions in frozen vocabulary coordinates."""

import numpy as np


def prior(bank):
    counts = np.bincount(bank["train"].ravel(), minlength=len(bank["terms"])) + 1
    return counts / counts.sum()


def interaction(bank, p, lag):
    n = len(p)
    train = bank["train"]
    keys = train[:, :-lag].astype(np.int32) * n + train[:, lag:]
    matrix = np.bincount(keys.ravel(), minlength=n * n).reshape(n, n).astype(float)
    inputs = matrix.sum(1) + 1
    # log conditional - log prior, up to a row offset that centering removes.
    matrix /= 32 * p
    np.log1p(matrix, out=matrix)
    matrix -= (matrix @ p)[:, None]
    return matrix, inputs / inputs.sum()


def compile_head(e, table, rows, cols):
    # In whitened coordinates left and right are orthonormal, so ordinary
    # rank truncation solves the weighted projection problem.
    x = np.sqrt(rows)[:, None]
    y = np.sqrt(cols)[:, None]
    left, r = np.linalg.qr(x * e)
    right, s = np.linalg.qr(y * e)
    core = (left * x).T @ table @ (right * y)
    u, d, vt = np.linalg.svd(core, full_matrices=False)
    root = np.sqrt(d[:64]) * 64**0.25
    q = e @ np.linalg.solve(r, u[:, :64] * root)
    k = e @ np.linalg.solve(s, vt[:64].T * root)
    return q, k


def apply(head, ids):
    q, k = head
    return q[ids] @ k.T / 8


def at_lag(bank, p, lag):
    table, rows = interaction(bank, p, lag)
    return compile_head(bank["E"], table, rows, p)


def variants(bank):
    p = prior(bank)
    logp = np.log(p)
    last = bank["x"][:, -1]
    table, rows = interaction(bank, p, 1)
    weighted = compile_head(bank["E"], table, rows, p)
    yield "conditional", apply(weighted, last) + logp
    uniform = np.ones_like(p) / len(p)
    plain = compile_head(bank["E"], table, uniform, uniform)
    yield "uniform_fit", apply(plain, last) + logp
    yield "prior", np.broadcast_to(logp, (len(last), len(p)))
    yield "exact_table", table[last] + logp
    yield "original_immediate", bank["heads"][0, last]
