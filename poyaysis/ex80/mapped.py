"""Share ex79 table entries only within a given head's behavioral classes."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from evaluate import ensemble, quality
from refine import metrics, replay


def mapped(ids, labels, modes):
    header = np.column_stack([labels, modes]).astype("<u2")
    assert header.shape == (4, 385)
    return replay(ids, [256, 1, 1, 15, 0, 3], header.tobytes())


def choose(maps):
    d = np.load("build/select.npz")
    ids = d["ids"]
    q = d["ref"].reshape(-1, 384)

    def measure(item):
        head, lag, mode = item
        modes = np.zeros(4, int)
        modes[head] = mode
        p = mapped(ids, maps[lag], modes)[2]
        return dict(head=head, lag=lag, mode=mode, **metrics(p, q))

    with ThreadPoolExecutor(3) as pool:
        grid = list(
            pool.map(measure, [(h, l, m + 1) for h, l, m in np.ndindex(4, 2, 3)])
        )
    best = [
        min((r for r in grid if r["head"] == h), key=lambda r: r["tv"])
        for h in range(4)
    ]
    return grid, best


def main():
    maps = np.load("build/classes.npy")
    grid, best = choose(maps)
    print(best, flush=True)
    labels = np.stack([maps[r["lag"], h] for h, r in enumerate(best)])
    modes = np.array([r["mode"] for r in best])
    datasets = [np.load("build/" + name + ".npz") for name in ("mapped", "noise")]
    ids = np.concatenate([d["ids"] for d in datasets])
    q = np.concatenate([d["ref"] for d in datasets]).reshape(-1, 384)
    split = datasets[0]["ids"].size
    result = {"selection": grid, "best": best, "arms": {}}
    base = {}

    def score(name, groups, mode, repair):
        d = mapped(ids, groups, mode)
        predictions = {"raw": d[2]}
        if repair:
            predictions["forest"] = ensemble("vote", d + (None,))
        row = {}
        for kind, p in predictions.items():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-9)
            if name == "baseline":
                base[kind] = (p.argmax(1) == q.argmax(1)).astype(int)
            for suffix, index in [
                ("poetry", slice(None, split)),
                ("noise", slice(split, None)),
            ]:
                row[kind + "_" + suffix] = quality(
                    p[index], q[index], base[kind][index]
                )
        result["arms"][name] = row
        print(name, row["raw_poetry"]["agreement"], flush=True)

    score("baseline", labels, np.zeros(4), True)
    for h in range(4):
        score("head" + str(h), labels, modes * (np.arange(4) == h), False)
    score("selected", labels, modes, True)
    score("swapped", labels[[1, 0, 3, 2]], modes, True)
    score(
        "shuffled", labels[:, np.random.default_rng(8073).permutation(384)], modes, True
    )
    for h, row in enumerate(labels):
        score("shared" + str(h), np.tile(row, (4, 1)), modes, False)
    for mode, name in enumerate(["keys", "values", "both"], 1):
        score(name, labels, np.full(4, mode), False)
    Path("mapped.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
