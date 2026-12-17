import numpy as np


def fit(e, graph, alpha=0.01):
    ops = []
    for edges in graph:
        a, b = e[edges.T]
        ops.append(np.linalg.solve(a.T @ a + alpha * np.eye(e.shape[1]), a.T @ b).T)
    return np.array(ops)
