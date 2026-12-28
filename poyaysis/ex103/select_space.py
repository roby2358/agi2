"""Choose a subspace by closure under the five corpus operations."""

import numpy as np


def select(space, ops, width):
    u, s = space
    incoming = [t.T @ u for t in ops.values()]
    energy = sum(np.sum(x * x, axis=0) for x in incoming)
    weights = sum((u.T @ x) ** 2 for x in incoming)
    link = weights + weights.T
    diag = np.diag(weights)
    keep = np.arange(width)
    floor = 0.9 * energy[keep].sum()
    history = []
    while True:
        other = np.setdiff1d(np.arange(len(s)), keep)
        total = energy[keep].sum()
        inside = weights[np.ix_(keep, keep)].sum()
        history.append(float(np.sqrt(max(0, 1 - inside / total))))
        # Every one-for-one exchange, correcting for diagonals and the removed link.
        touch = link[:, keep].sum(axis=1)
        lost = touch[keep] - diag[keep]
        gained = touch[other] + diag[other]
        new_inside = inside - lost[:, None] + gained - link[np.ix_(keep, other)]
        new_total = total - energy[keep, None] + energy[other]
        ratio = np.where(new_total >= floor, new_inside / new_total, -np.inf)
        i, j = np.unravel_index(ratio.argmax(), ratio.shape)
        if ratio[i, j] <= inside / total + 1e-12:
            break
        keep[i] = other[j]
    return (u[:, keep], s[keep]), dict(indices=keep.tolist(), residuals=history)
