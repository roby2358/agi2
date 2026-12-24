"""Additional disagreement rounds. Every split uses frozen hard-program features."""

import numpy as np
import json
from pathlib import Path
from refine import fit, apply, data, metrics


def enriched(d):
    ids, x, p, q = d
    # Include observable history. For IDs 0 through 63, track recency
    # and a flag for the previous character.
    tokens = ids.reshape(-1, 64)
    seen = np.full((len(tokens), 384), -1, dtype=np.int16)
    features = np.empty((len(tokens), 64, 128), dtype=np.int16)
    for t in range(64):
        features[:, t, :64] = np.where(seen[:, :64] < 0, 0, t - seen[:, :64])
        features[:, t, 64:] = tokens[:, t, None] == np.arange(64)
        seen[np.arange(len(tokens)), tokens[:, t]] = t
    recent = features[:, :, :64].reshape(len(ids), -1)
    prev = np.zeros((len(tokens), 64, 64))
    prev[:, 1:] = features[:, :-1, 64:]
    return (
        ids,
        np.column_stack((x, p[:, :64], recent, prev.reshape(len(ids), -1))),
        p,
        q,
    )


def develop(name, setting):
    train = enriched(data("fit", setting))
    val = enriched(data("select", setting))
    rng = np.random.default_rng(800)

    def subset(dataset, cols, prob):
        return dataset[0], dataset[1][:, cols], prob, dataset[3]

    total_train = np.zeros_like(train[2])
    total_val = np.zeros_like(val[2])
    grid = []
    trees = []
    for r in range(1, 33):
        cols = np.r_[rng.choice(train[1].shape[1], 72, replace=False), 128, 129]
        # Recompute misses using the combined student at the last round.
        prev = train[2] if r == 1 else 0.25 * train[2] + 0.75 * total_train / (r - 1)
        rules = fit(subset(train, cols, prev))
        trees.append((cols, rules))
        for d, total in ((train, total_train), (val, total_val)):
            total += apply(subset(d, cols, d[2]), rules, 1, 1.0)[0]
        if r in (1, 2, 4, 8, 16, 32):
            for alpha in (0.25, 0.5, 0.75, 0.875, 1.0):
                y = (1 - alpha) * val[2] + alpha * total_val / r
                grid.append(
                    dict(
                        rounds=r,
                        nodes=sum(len(item[1][1]) for item in trees),
                        alpha=alpha,
                        **metrics(y, val[3]),
                    )
                )
            print(name, r, max(grid, key=lambda k: k["agreement"]), flush=True)
    best = max(grid, key=lambda k: (k["agreement"], -k["tv"]))
    Path(f"{name}.json").write_text(
        json.dumps(dict(setting=setting, grid=grid, best=best), indent=1) + "\n"
    )
    # Save an array-only executable tree representation for replay.
    save_trees(name, trees[: best["rounds"]])


def save_trees(name, trees):
    obj = {}
    for i, (cols, (roots, nodes)) in enumerate(trees):
        obj[f"roots{i}"] = np.array([roots.get(c, -1) for c in range(384)])
        obj[f"nodes{i}"] = np.array(
            [
                [cols[n["col"]], n["threshold"], n["left"], n["right"]]
                if "col" in n
                else [-1 if n["errors"] else -2, 0, 0, 0]
                for n in nodes
            ]
        )
        obj[f"mean{i}"] = np.array([n["mean"] for n in nodes])
    np.savez(f"build/{name}.npz", **obj)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    settings = json.loads(Path("settings.json").read_text())
    with ProcessPoolExecutor(2) as pool:
        jobs = [
            pool.submit(develop, k, settings[k]["setting"]) for k in ("hard", "vote")
        ]
        for job in jobs:
            job.result()
