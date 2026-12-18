import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def basis(x, k):
    center = x.mean(0)
    _, s, v = np.linalg.svd(x - center, full_matrices=False)
    return center, v[:k].T, float((s[:k] ** 2).sum() / (s @ s))


def residual(m, a, b):
    left = m @ a
    right = b @ m
    norm = lambda z: np.linalg.norm(z, axis=(-2, -1))
    return norm(left - right) / np.maximum(norm(left) + norm(right), 1e-12)


def operators(x, edges):
    # Rows 0:24 fit, 24:28 tune, 28:32 report. Full coordinates used
    # for the 31-D diagnostic because 24 anchors cannot span them.
    order = np.random.default_rng(917).permutation(32)
    fit, val, test = np.split(order, [24, 28])

    def ridge(idx, y, r):
        a = x[idx]
        return np.linalg.solve(a.T @ a + r * np.eye(a.shape[1]), a.T @ y[idx]).T

    ops = []
    scores = []
    for edge in edges:
        y = x[edge]

        def error(r, y=y):
            return np.linalg.norm(x[val] @ ridge(fit, y, r).T - y[val])

        r = min([1e-6, 0.001, 0.1, 1, 10], key=error)
        mat = ridge(fit, y, r)
        scores.append(
            (np.argmax(unit(x[test] @ mat.T) @ unit(x).T, 1) == edge[test]).mean()
        )
        ops.append(ridge(order, y, r) if x.shape[1] > 24 else mat)
    return np.array(ops), float(np.mean(scores))


def retrieve(x, y, m):
    return (unit(x @ m.swapaxes(-1, -2)) @ unit(y).T).argmax(-1)
