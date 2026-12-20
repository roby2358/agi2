"""Exact implicit span projectors and adaptive width selection."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex62"))
from study import data


def spans(g, n):
    """Ordered tensor-product kernel on all sliding spans."""
    m = g.shape[-1] - n + 1
    k = g[..., :m, :m].copy()
    for j in range(1, n):
        k *= g[..., j : j + m, j : j + m]
    return k


def search(z, n):
    t = z[n:].T @ z[:-n]
    _, v = np.linalg.eigh(t.T @ t + t @ t.T)
    v = v[:, ::-1]
    energy = (v.T @ t @ v) ** 2
    total = energy.sum()
    choices = []
    for r in range(1, len(v) // 2 + 1):
        kept = energy[:r, :r].sum() / total
        rest = energy[r:, r:].sum() / total
        if min(kept, rest) >= 0.05:
            choices.append((float(np.sqrt(max(0, 1 - kept - rest))), r))
    if choices:
        err, r = min(choices)
        return err, v[:, :r]


def extract(g, n):
    w, u = np.linalg.eigh(spans(g, n))
    use = w > 1e-12 * w[-1]
    scale = np.sqrt(w[use])
    z = u[:, use] * scale
    result = search(z, n)
    if result:
        err, v = result
        return err, (u[:, use] / scale) @ v


def sanity():
    rng = np.random.default_rng(65)
    errors = []
    x = rng.normal(size=(16, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    for n in range(1, 6):
        s = x[: 17 - n]
        for i in range(1, n):
            s = np.einsum("ij,ik->ijk", s, x[i : i + 17 - n]).reshape(len(s), -1)
        assert np.allclose(s @ s.T, spans(x @ x.T, n))
        err, c = extract(x @ x.T, n)
        basis = s.T @ c
        p = basis @ basis.T
        t = s[n:].T @ s[:-n]
        explicit = np.linalg.norm(p @ t - t @ p) / np.linalg.norm(t)
        assert np.allclose(basis.T @ basis, np.eye(c.shape[1]))
        assert abs(explicit - err) < 1e-8
        errors.append(float(abs(explicit - err)))
    return errors


def measure(ids, token_gram, n):
    records = []
    for i, window in enumerate(ids):
        out = extract(token_gram[np.ix_(window, window)], n)
        if out:
            records.append((i, *out))
    ix, err, coef = zip(*records)
    w = ids[list(ix)]
    ranks = np.array([a.shape[1] for a in coef])
    max_rank = int(ranks.max())
    c = np.stack([np.pad(a, ((0, 0), (0, max_rank - a.shape[1]))) for a in coef])
    sim = np.eye(len(w))
    for i in range(1, len(w)):
        k = spans(token_gram[w[i, :, None], w[:i, None, :]], n)
        cross = c[i].T @ k @ c[:i]
        sim[i, :i] = (cross**2).sum((1, 2)) / np.sqrt(ranks[i] * ranks[:i])
        sim[:i, i] = sim[i, :i]
    assert sim.max() < 1 + 1e-7
    tree = linkage(squareform(1 - np.minimum(sim, 1)), method="complete")
    sensitivity = {}
    for threshold in (0.7, 0.8, 0.85, 0.9, 0.95):
        labels = fcluster(tree, 1 - threshold, criterion="distance")
        support = {}
        for i, label in zip(ix, labels):
            support.setdefault(int(label), set()).add(i // 4)
        sensitivity[str(threshold)] = sum(len(g) > 1 for g in support.values())
    labels = fcluster(tree, 1 - 0.9, criterion="distance")
    stories = np.array(ix) // 4
    sim[stories[:, None] == stories[None, :]] = 0
    left, right = np.unravel_index(sim.argmax(), sim.shape)
    groups = {}
    for i, label in zip(ix, labels):
        groups.setdefault(int(label), []).append(i)
    repeated = [a for a in groups.values() if len({i // 4 for i in a}) > 1]
    covered = [i for a in repeated for i in a]
    return {
        "width": n,
        "thresholds": sensitivity,
        "best_pair": [ix[left], ix[right]],
        "best_cosine": float(sim[left, right]),
        "candidates": len(ix),
        "median_error": float(np.median(err)),
        "ranks": np.bincount(ranks).tolist(),
        "clusters": len(groups),
        "repeated": len(repeated),
        "covered": len(covered),
        "stories": len({i // 4 for i in covered}),
        "recurrent_groups": repeated,
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    group = stories if seed is None else [rng.permutation(s) for s in stories]
    windows = np.random.default_rng(590)
    ids = np.stack(
        [
            s[j : j + 16]
            for s in group
            for a in np.array_split(np.arange(len(s)), 4)
            for j in [windows.integers(a[0], a[-1] - 14)]
        ]
    )
    best = np.zeros(len(ids), dtype=int)
    stats = []
    for n in range(1, 6):
        row = measure(ids, gram, n)
        for members in row["recurrent_groups"]:
            best[members] = n
        stats.append(row)
        print(seed, n, row["repeated"], row["covered"], row["median_error"], flush=True)
    return {
        "widths": stats,
        "longest": np.bincount(best, minlength=6).tolist(),
        "selected": best.tolist(),
    }, ids


def run():
    global stories, gram
    import multiprocessing

    start = time.monotonic()
    checks = sanity()
    tok, x, parts, rows = data()
    stories = parts[0]
    gram = x @ x.T
    seeds = [None, 610, 611, 612]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        trials = list(pool.map(trial, seeds))
    results = {str(seed or "intact"): trial[0] for seed, trial in zip(seeds, trials)}
    for row in results["intact"]["widths"]:
        row["best_text"] = [
            tok.decode(trials[0][1][i].tolist()) for i in row["best_pair"]
        ]
    result = {
        "rows": rows["discovery"],
        "checks": checks,
        "runs": results,
        "seconds": time.monotonic() - start,
        "worker_mib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (HERE / "pilot.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
