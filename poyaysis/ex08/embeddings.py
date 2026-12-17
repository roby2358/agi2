from collections import Counter
import numpy as np
from domains import N


def features(graph):
    adj = [[] for _ in range(N)]
    for r, edges in enumerate(graph, 1):
        for u, v in edges:
            adj[u].append((r, v))
            adj[v].append((-r, u))
    cols = {}
    rows = []
    for i in range(N):
        counts = Counter()
        walks = [((), i)]
        for _ in range(3):
            walks = [(path + (r,), v) for path, u in walks for r, v in adj[u]]
            counts.update(cols.setdefault(path, len(cols)) for path, _ in walks)
        rows.append(counts)
    a = np.zeros((N, len(cols)))
    for i, row in enumerate(rows):
        a[i, list(row)] = list(row.values())
    return a


def embed(a):
    u, s, _ = np.linalg.svd(np.log1p(a), full_matrices=False)
    rank = (s > s[0] * 1e-10).sum()
    return u[:, :rank] * s[:rank]
