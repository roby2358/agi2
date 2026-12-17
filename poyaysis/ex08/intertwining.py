import numpy as np
from scipy.linalg import solve


def constraint(x, y):
    eye = np.eye(len(x))
    return np.kron(x.T, eye) - np.kron(eye, y)


def gram(x, y):
    # Sum C.T @ C analytically to avoid materializing a tall matrix.
    eye = np.eye(x.shape[1])
    cross = np.einsum("rij,rab->iajb", x, y).reshape(x.shape[1] ** 2, -1)
    return (
        np.kron((x @ x.transpose(0, 2, 1)).sum(0), eye)
        + np.kron(eye, (y.transpose(0, 2, 1) @ y).sum(0))
        - cross
        - cross.T
    )


def mapped(a, b, g, weight=1.0, mu=1e-5):
    k = a.shape[1]
    h = weight * g + np.kron(a.T @ a, np.eye(k))
    h.flat[:: k * k + 1] += mu
    return solve(h, (b.T @ a).ravel("F"), assume_a="pos").reshape(k, k, order="F")


def procrustes(a, b, rng):
    u, s, v = np.linalg.svd(b.T @ a)
    r = (s > s[0] * 1e-10).sum()
    # Randomize the unconstrained orthogonal completion to avoid SVD sign leakage.
    q, t = np.linalg.qr(rng.normal(size=(len(s) - r,) * 2))
    return u[:, :r] @ v[:r] + u[:, r:] @ (q * np.sign(t.diagonal())) @ v[r:]
