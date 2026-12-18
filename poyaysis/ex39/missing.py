"""Withhold unordered pairs across all predicates before compiling contexts."""

import gzip, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex37"))
from experiment import compile_space, sketch, graph, top


def split(new=False):
    rows = json.load(gzip.open(ROOT / "sota/stories.json.gz"))["rows"]
    rng = np.random.default_rng(39 + int(new))
    result = {}
    for verb in ["in", "on", "is", "with", "modifies"]:
        choices = [
            (a, b)
            for a, v, b, n in rows
            if v == verb and ((a >= 3000) if new else max(a, b) < 3000)
        ]
        rng.shuffle(choices)
        unique = dict(choices)
        result[verb] = np.array(list(unique.items())[: 300 if new else 450])
    return result


def prepare(size):
    groups = [split()]
    if size > 3000:
        groups.append(split(True))
    excluded = {
        tuple(sorted(pair))
        for group in groups
        for pairs in group.values()
        for pair in pairs
    }
    words, x, rows = compile_space(size, excluded)
    assert all(
        (min(a, b), max(a, b)) not in excluded for a, b in zip(rows["a"], rows["b"])
    )
    return words, x, rows, groups


def votes(z, q, t, k=16):
    sim = z[q] @ z.T
    if hasattr(sim, "toarray"):
        sim = sim.toarray()
    ids = top(sim, q, k)
    weights = np.maximum(0, np.take_along_axis(sim, ids, axis=1))
    from scipy.sparse import csr_matrix

    neighbors = csr_matrix(
        (weights.ravel(), ids.ravel(), np.arange(len(q) + 1) * k),
        shape=(len(q), z.shape[0]),
    )
    return (neighbors @ t.T).toarray()


def rank(scores, t, q, y):
    s = scores.copy()
    s[t[:, q].T.toarray() > 0] = 0
    s[np.arange(len(q)), q] = 0
    val = s[np.arange(len(q)), y]
    return np.where(
        val > 0,
        1
        + (s > val[:, None]).sum(1)
        + ((s == val[:, None]) & (np.arange(s.shape[1]) < y[:, None])).sum(1),
        s.shape[1] + 1,
    ), s.max(1) > 0


if __name__ == "__main__":
    words, x, rows, (group,) = prepare(3000)
    z = sketch(x, 512)
    total = np.zeros((4, 3), int)
    for verb, pairs in group.items():
        q, y = pairs[:150].T
        t = graph(rows, 3000, verb)
        pop = np.tile(t.getnnz(1), (len(q), 1))
        results = []
        for s in [pop, votes(x, np.roll(q, 1), t), votes(z, q, t), votes(x, q, t)]:
            r, c = rank(s, t, q, y)
            results.append([int(sum(r == 1)), int(sum(r <= 10)), int(sum(c))])
        print(verb, results)
        total += results
    print(total)
