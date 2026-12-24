"""Pool recurring prediction errors by current character and earlier head class."""

import json
from pathlib import Path

import numpy as np

from evaluate import ensemble, quality, read
from refine import data, metrics


def keys(ids, lag, labels):
    tokens = ids.reshape(-1, 64)
    n = labels.max() + 1
    result = tokens * (n + 1) + n
    result[:, lag:] = tokens[:, lag:] * (n + 1) + labels[tokens[:, :-lag]]
    return result.ravel()


def correction(train, query, maps):
    ids, _, p, q = train
    delta = q - p
    out = np.zeros((len(query), 384))
    for lag, heads in zip((1, 7), maps):
        for labels in heads:
            ix = keys(ids, lag, labels)
            table = np.zeros((384 * (labels.max() + 2), 384))
            np.add.at(table, ix, delta)
            counts = np.bincount(ix, minlength=len(table))
            look = keys(query, lag, labels)
            out += table[look] / (counts[look, None] + 4)
    return out / (len(maps) * len(maps[0]))


def adjust(p, d, scale):
    y = np.maximum(p + scale * d, 0)
    return y / y.sum(1, keepdims=True)


def evaluate(train, query, maps, bases):
    d = correction(train, query[0], maps)
    stats = {}
    for name, p in bases.items():
        q = query[3]
        sel = slice(0, 6144)
        grid = {
            s: metrics(adjust(p[sel], d[sel], s), q[sel])
            for s in (0, 0.125, 0.25, 0.5, 1, 2)
        }
        scale = max(grid, key=lambda s: (grid[s]["agreement"], -grid[s]["tv"]))
        y = adjust(p, d, scale)
        base = (p.argmax(1) == q.argmax(1)).astype(int)
        stats[name] = {"scale": scale, "grid": grid}
        for split, index in [
            ("poems", slice(6144, 18432)),
            ("shuffled", slice(18432, None)),
        ]:
            stats[name][split] = quality(y[index], q[index], base[index])
    return stats


def main():
    setting = read("vote")["setting"]
    train = data("fit", setting)
    query = tuple(
        np.concatenate(parts)
        for parts in zip(data("select", setting), data("probe", setting))
    )
    bases = {"raw": query[2], "forest": ensemble("vote", query)}
    maps = np.load("build/classes.npy")
    rng = np.random.default_rng(8063)
    arms = {
        "heads": maps,
        "random": maps[:, :, rng.permutation(384)],
        "identity": np.tile(np.arange(384), (2, 1, 1)),
        "boundary": np.zeros((2, 1, 384), int),
    }
    results = {}
    for name, m in arms.items():
        results[name] = evaluate(train, query, m, bases)
        print(
            name,
            [(r["scale"], r["poems"]["agreement"]) for r in results[name].values()],
            flush=True,
        )
    Path("pooling.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
