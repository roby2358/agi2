"""Ground truth is used for generation, supervision and scoring only."""

import numpy as np

ROLES = [
    ("King", "CEO"),
    ("Kingdom", "Company"),
    ("Decree", "Directive"),
    ("Palace", "Headquarters"),
    ("Prince", "Deputy"),
    ("Treasury", "Budget"),
]
for i in range(1, 8):
    ROLES.extend(
        (f"{a} {i}", f"{b} {i}")
        for a, b in [
            ("Province", "Division"),
            ("Governor", "Manager"),
            ("City", "Office"),
            ("Official", "Supervisor"),
            ("Subject", "Employee"),
        ]
    )
N = len(ROLES)
REL = "governs contains issues occupies reports belongs advises funds appoints visits".split()


def world(rng):
    edges = [
        (0, 0, 1),
        (1, 1, 3),
        (0, 2, 2),
        (0, 3, 3),
        (4, 4, 0),
        (4, 6, 0),
        (5, 7, 1),
        (0, 8, 4),
        (1, 1, 5),
    ]
    for p in range(6, N, 5):
        g, c, o, s = range(p + 1, p + 5)
        edges.extend(
            [
                (g, 0, p),
                (1, 1, p),
                (p, 1, c),
                (g, 4, 0),
                (o, 4, g),
                (s, 5, 1),
                (s, 5, c),
                (o, 3, c),
                (0, 8, g),
                (g, 8, o),
                (5, 7, p),
                (g, 2, 2),
                (o, 6, g),
            ]
        )
        for u in (g, o, s):
            for v in rng.choice(range(8, N, 5), rng.integers(1, 4), replace=False):
                edges.append((u, 9, int(v)))
    rng.shuffle(edges)
    return edges


def encode(edges, ids, labels, rng, noise=0):
    # Replace a fraction of destinations without duplicating facts.
    facts = set(edges)
    for u, r, v in edges[: round(noise * len(edges))]:
        w = rng.integers(N)
        while w == u or (u, r, w) in facts:
            w = rng.integers(N)
        facts.remove((u, r, v))
        facts.add((u, r, w))
    graph = [[] for _ in REL]
    for u, r, v in facts:
        graph[labels[r]].append((ids[u], ids[v]))
    return [np.array(sorted(group)) for group in graph]
