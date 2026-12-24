"""Discover shared first-layer character classes without lexical labels."""

import json
from pathlib import Path

import numpy as np

from exceptions import (
    Daughter,
    V,
    abstract,
    balanced,
    categories,
    compile_rules,
    draw,
    exact,
    expand,
    frequency,
    order,
    predict,
    quality,
    torch,
)


def profiles(truth):
    scores, values = truth

    def normalize(block):
        rows = block.transpose(1, 0, 2).reshape(block.shape[1], -1)
        centered = rows - rows.mean(0)
        return centered / np.linalg.norm(centered)

    return np.column_stack(
        [
            normalize(scores),
            normalize(scores.transpose(0, 2, 1)),
            normalize(values) * np.sqrt(2),
        ]
    )


def hierarchy(x, weights):
    # Update squared centroid distances after each least-cost merge.
    norm = np.square(x).sum(1)
    d = np.maximum(norm[:, None] + norm[None, :] - 2 * x @ x.T, 0)
    w = weights.astype(float).copy()
    cost = d / (1 / w[:, None] + 1 / w[None, :])
    np.fill_diagonal(cost, np.inf)
    for _ in range(len(w) - 1):
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        yield int(i), int(j), float(cost[i, j])
        a, b = w[i], w[j]
        merged = ((a + w) * cost[i] + (b + w) * cost[j] - w * cost[i, j]) / (a + b + w)
        w[i] += b
        cost[i] = cost[:, i] = merged
        cost[i, i] = np.inf
        cost[j] = cost[:, j] = np.inf


def ward(x, weights, k):
    from itertools import islice

    labels = np.arange(len(weights))
    for i, j, _ in islice(hierarchy(x, weights), len(weights) - k):
        labels[labels == j] = i
    return np.unique(labels, return_inverse=True)[1]


def groups(truth, counts):
    x = profiles(truth)
    return {"uniform": ward(x, np.ones(V), 41), "frequency": ward(x, counts[1] + 1, 41)}


def shuffle_shared(labels):
    shared = np.bincount(labels)[labels] > 1
    control = labels.copy()
    control[shared] = np.random.default_rng(8134).permutation(labels[shared])
    return control


def compare(m, ids, truth, counts, maps):
    ref = m.forward(ids).exp().numpy().reshape(-1, V)
    cut = 192 * 64
    results = {}
    reference = {}
    flat, _ = abstract(truth, np.zeros(V, int))
    denom = [np.square(a - b).sum() for a, b in zip(truth, flat)]
    target_size = abstract(truth, maps["manual"])[1]
    for name, labels in maps.items():
        base, size = abstract(truth, labels)
        ranking = order(truth, base, counts)
        rows = {}
        results[name] = {
            "groups": [
                m.decode(np.flatnonzero(labels == j).tolist())
                for j in np.unique(labels)
            ],
            "base": size,
            "rows": rows,
        }
        for n, k in [
            (0, 0),
            (128, 4),
            (512, 16),
            (2048, 32),
            (8192, 64),
            (32768, 128),
            (65536, 256),
        ]:
            # Compare literal zero corrections and equal scalar budgets thereafter.
            budget = (
                (n + target_size[0] - size[0], k + target_size[1] - size[1])
                if n or name == "flat"
                else (0, 0)
            )
            program = compile_rules(labels, truth, base, ranking, budget)
            if n == 2048:
                np.savez(f"build/discovered_{name}.npz", **program)
            tables = expand(program)
            pred = predict(m, ids, tables)
            if name == "manual":
                reference[n] = (pred.argmax(1) == ref.argmax(1)).astype(int)
            row = rows[n] = {
                "budget": budget,
                "table_gain": [
                    float(1 - np.square(a - b).sum() / d)
                    for a, b, d in zip(truth, tables, denom)
                ],
            }
            for split, i in [
                ("poetry", slice(None, cut)),
                ("balanced", slice(cut, None)),
            ]:
                row[split] = quality(pred[i], ref[i], reference[n][i])
            print(
                name,
                n,
                row["poetry"]["agreement"],
                row["balanced"]["agreement"],
                flush=True,
            )
    return results


def main():
    m = Daughter.load("../ex76")
    truth = exact(m)
    train = np.load("build/fit.npz")["ids"]
    counts = frequency(train)
    learned = groups(truth, counts)
    maps = {
        "manual": categories(m),
        **learned,
        "shared_shuffle": shuffle_shared(learned["frequency"]),
        "flat": np.zeros(V, int),
        "shuffle": np.random.default_rng(8133).permutation(learned["frequency"]),
    }
    ids = torch.cat([draw(m, 8130, 96), draw(m, 8131, 96), balanced(8132, 48)])
    assert len(set(map(tuple, ids.tolist()))) == len(ids)
    assert set(map(tuple, train.tolist())).isdisjoint(map(tuple, ids.tolist()))
    results = compare(m, ids, truth, counts, maps)
    Path("discover.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
