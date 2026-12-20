"""Greedy ridge selection conditional on the token and earlier head outputs."""

import numpy as np

WIDTHS = (12, 24, 48, 96, 192, 384)


def refit(train, val, ids):
    # Exact joint fit with an unpenalized constant.
    ix = np.r_[np.arange(65), 65 + np.asarray(ids, dtype=int)]
    g, b = train
    v, h = val
    a = g[np.ix_(ix, ix)] + np.eye(len(ix))
    a[0, 0] -= 1
    w = np.linalg.solve(a, b[ix])
    loss = 1 + np.sum(w * (v[np.ix_(ix, ix)] @ w - 2 * h[ix])) / v[0, 0]
    return w, float(loss)


def eliminate(train, val):
    # Residualize all candidate columns against the 65 mandatory features.
    a, b = train
    v, h = val
    a = a + np.eye(len(a))
    a[0, 0] -= 1
    x = slice(0, 65)
    y = slice(65, None)
    r = np.linalg.solve(a[x, x], a[x, y])
    w = np.linalg.solve(a[x, x], b[x])
    cross = v[y, x] - r.T @ v[x, x]
    return (
        a[y, y] - a[y, x] @ r,
        b[y] - r.T @ b[x],
        v[y, y] - r.T @ v[x, y] - cross @ r,
        h[y] - r.T @ h[x] - cross @ w,
    )


def gains(a, b, g, h, count):
    # With one extra column i the prediction update is a validation
    # residual column times b[i]/a[i,i]. Expand its squared loss.
    den = a.diagonal()
    dot = np.einsum("ij,ij->i", b, h)
    norm = np.einsum("ij,ij->i", b, b)
    return (2 * dot - norm * g.diagonal() / den) / den / count


def greedy(train, val, limit):
    a, b, g, h = eliminate(train, val)
    ids = []
    path = []
    _, base = refit(train, val, [])
    for _ in range(limit):
        gain = gains(a, b, g, h, val[0][0, 0])
        gain[ids] = -np.inf
        j = int(gain.argmax())
        assert np.isfinite(gain[j])
        if len(ids) in (0, 12, 96, 383):
            # Compare the best and two alternatives to independent joint solves.
            for k in np.argsort(gain)[-3:]:
                _, loss = refit(train, val, ids + [int(k)])
                assert abs(loss - (base - sum(path) - gain[k])) < 1e-9
        ids.append(j)
        path.append(float(gain[j]))
        den = a[j, j]
        d = a[:, j] / den
        cross = g[:, j] - d * g[j, j]
        h -= np.outer(d, h[j])
        h -= np.outer(cross, b[j] / den)
        g -= np.outer(d, g[j])
        g -= np.outer(cross, d)
        b -= np.outer(d, b[j])
        a -= np.outer(d, a[j])
        a[j, j] = 1  # avoid dividing by zero in excluded rows
    return ids, path
