"""Maximum coverage of content words by a one-to-one semantic alignment."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match(edges):
    """Zero edges give the same reward as leaving a token unmatched."""
    left, right = linear_sum_assignment(edges, maximize=True)
    return edges[left, right].sum()


def score(bank):
    z = bank["E"] @ bank["T"][3]
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    affinity = np.maximum(z @ z.T, 0)
    content = bank["content"]
    shape = bank["y"].shape[:2]
    paired, free, different = np.zeros((3, *shape))
    for i, (call, answers) in enumerate(zip(bank["x"], bank["y"], strict=True)):
        x = call[content[call]]
        if not len(x):
            continue
        for j, answer in enumerate(answers):
            y = answer[content[answer]]
            if not len(y):
                continue
            edges = affinity[np.ix_(x, y)]
            size = len(x) + len(y)
            paired[i, j] = 2 * match(edges) / size
            free[i, j] = (edges.max(0).sum() + edges.max(1).sum()) / size
            edges[x[:, None] == y] = 0
            different[i, j] = 2 * match(edges) / size
    return {"paired": paired, "free": free, "different": different}
