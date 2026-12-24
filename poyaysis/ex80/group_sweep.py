"""Cache all first-layer Ward cuts for the interactive ex80 notebook."""

import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from discover import hierarchy, profiles
from exceptions import (
    Daughter,
    V,
    abstract,
    exact,
    frequency,
    order,
    predict,
    restore,
    torch,
)

BUDGETS = [
    (0, 0),
    (128, 4),
    (512, 16),
    (2048, 32),
    (8192, 64),
    (32768, 128),
    (65536, 256),
]
POEMS = 32
STRESS = 12


def cuts(tree):
    labels = np.arange(V)
    yield labels.copy()
    for i, j, _ in tree[:-1]:
        labels[labels == j] = i
        yield np.unique(labels, return_inverse=True)[1]


def measure(labels):
    base, (pairs, k) = abstract(truth, labels)
    rank = order(truth, base, counts)
    results = []
    for a, b in BUDGETS:
        tables = restore(truth, base, rank, (a, b))
        p = predict(model, ids, tables).argmax(1)
        hit = (p == target).reshape(-1, 64)
        results.append([int(hit[:POEMS].sum()), int(hit[POEMS:].sum())])
    return [k, 4 * pairs + 256 * k, results]


def main():
    global truth, counts, model, ids, target
    torch.set_num_threads(1)
    model = Daughter.load("../ex76")
    truth = exact(model)
    counts = frequency(np.load("build/fit.npz")["ids"])
    ids = torch.tensor(
        np.concatenate(
            [
                np.load(f"build/{name}.npz")["ids"][:n]
                for name, n in [("test", POEMS), ("stress", STRESS)]
            ]
        )
    )
    target = model.forward(ids).argmax(2).numpy().ravel()
    x = profiles(truth)
    out = {
        "vocab": list(model.vocab),
        "budgets": BUDGETS,
        "sizes": [POEMS * 64, STRESS * 64],
        "runs": {},
    }
    for name, w in [("frequency", counts[1] + 1), ("uniform", np.ones(V))]:
        tree = list(hierarchy(x, w))
        rows = []
        with mp.get_context("fork").Pool(8) as pool:
            for row in pool.imap(measure, cuts(tree)):
                rows.append(row)
                if len(rows) % 50 == 0:
                    print(name, len(rows), flush=True)
        assert rows[0][2][0] == out["sizes"]
        out["runs"][name] = {"tree": tree, "rows": rows[::-1]}
        Path("build/group_sweep.json").write_text(json.dumps(out, ensure_ascii=False))
    Path("group_sweep.json").write_text(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
