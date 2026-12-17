"""Recover permutations from typed incidence, then transport facts."""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# Source, verb, destination. Regions are supplied, role numbers are scrambled.
CORE = {
    (0, 0, 1),
    (0, 1, 2),
    (1, 2, 2),
    (3, 3, 0),
    (4, 4, 0),
    (5, 5, 1),
    (6, 6, 2),
    (7, 7, 3),
    (3, 8, 1),
    (4, 8, 2),
    (5, 9, 0),
    (6, 9, 4),
    (7, 10, 1),
}


def profile(edges, n):
    x = np.zeros((n, 22))
    for a, r, b in edges:
        x[a, r] += 1
        x[b, 11 + r] += 1
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def align(left, right):
    sim = left @ right.T
    i, j = linear_sum_assignment(
        -np.column_stack([sim, np.full((len(left), len(left)), 0.44)])
    )
    return {int(a): int(b) for a, b in zip(i, j) if b < len(right)}


def move(edges, m):
    return {(m[a], r, m[b]) for a, r, b in edges if a in m and b in m}


def trial(seed, noise, missing, extra):
    rng = np.random.default_rng(seed)
    regions = []
    for i in range(8):
        ids = rng.permutation(8).tolist()
        if missing and i >= 4:
            ids.remove(int(rng.integers(3, 8)))
        truth = move(CORE, {role: j for j, role in enumerate(ids)})
        obs = set()
        for a, r, b in sorted(truth):
            if missing and i >= 4 and rng.random() < 0.15:
                continue
            if rng.random() < noise:
                b = int(rng.integers(len(ids)))
            obs.add((a, r, b))
        regions.append((ids, truth, obs, profile(obs, len(ids))))
    # Most edges, then most vertices. No designated role anchors.
    ref = max(range(8), key=lambda i: (len(regions[i][2]), len(regions[i][0])))
    ids, _, base, x = regions[ref]
    maps = [align(x, y) for *_, y in regions]
    # Perturb global symmetry by attaching unique external labels to each region.
    graph = {
        (8 * i + a, r, 8 * i + b)
        for i, (_, _, obs, _) in enumerate(regions)
        for a, r, b in obs
    }
    if extra:
        graph.update((8 * i, 11 + i, 64) for i in range(8))
    totals = np.zeros(11)
    for i, (roles, truth, obs, y) in enumerate(regions):
        if i == ref:
            continue
        m = maps[i]
        swap = {j: j for j in range(65)}
        for a, b in m.items():
            u, v = 8 * ref + a, 8 * i + b
            swap[u], swap[v] = v, u
        # Squared commutator norm summed over binary adjacency matrices.
        global_err = len(graph ^ move(graph, swap)) / len(graph)
        inv = {b: a for a, b in m.items()}
        local = move(base, m)
        restricted = move(move(obs, inv), m)
        local_err = len(local ^ restricted) / max(1, len(local))
        true_gap = {a for a, role in enumerate(ids) if role not in roles}
        gaps = set(range(len(ids))) - m.keys()
        predicted = local - obs
        totals += [
            sum(ids[a] == roles[b] for a, b in m.items()),
            len(roles),
            global_err,
            local_err,
            len(gaps & true_gap),
            len(gaps),
            len(true_gap),
            len(predicted & truth),
            len(predicted),
            len(truth - obs),
            1,
        ]
    return totals


if __name__ == "__main__":
    with Path(__file__).with_name("results.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "noise",
                "missing",
                "external",
                "role_recall",
                "global_error",
                "local_error",
                "node_P",
                "node_R",
                "edge_P",
                "edge_R",
            ]
        )
        for noise, missing, extra in [
            (0, 0, 0),
            (0, 0, 1),
            (0, 1, 1),
            (0.05, 1, 1),
            (0.2, 1, 1),
        ]:
            a, b, c, d, e, h, g, j, k, l, n = sum(
                trial(s, noise, missing, extra) for s in range(50)
            )
            w.writerow(
                [noise, missing, extra]
                + [
                    round(x / y, 4) if y else ""
                    for x, y in [(a, b), (c, n), (d, n), (e, h), (e, g), (j, k), (j, l)]
                ]
            )
