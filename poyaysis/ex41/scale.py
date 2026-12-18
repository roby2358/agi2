"""Replay fixed small-vocabulary probes alongside a new-word cohort."""

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex40"))
from selective import inspect_group, report
from missing import prepare, votes, rank, graph
from experiment import evaluate


def compare(size):
    words, x, rows, groups = prepare(size)
    fixed = groups[0]
    start = time.perf_counter()
    records = inspect_group(words, x, rows, fixed, slice(300, 450))
    print(
        "ms per probe incl graph", 1000 * (time.perf_counter() - start) / len(records)
    )
    report(records)
    ctrl = 0
    for verb, pairs in fixed.items():
        q, y = pairs[300:].T
        t = graph(rows, size, verb)
        r, _ = rank(votes(x, np.roll(q, 1), t), t, q, y)
        ctrl += sum(r <= 10)
    print("displaced", ctrl)
    if len(groups) > 1:
        print("new", {v: len(p) for v, p in groups[1].items()})
        fresh = inspect_group(words, x, rows, groups[1], slice(None))
        for lo, hi in [(0, 5), (6, 20), (21, 100000)]:
            print("degree", lo)
            report(fresh[(fresh[:, -1] >= lo) & (fresh[:, -1] <= hi)])
    if size == 10000:
        from scipy.sparse import save_npz

        save_npz(ROOT / "ex41/masked.npz", x)
    labels = [
        (words[a], verb, words[b])
        for verb, pairs in fixed.items()
        for a, b in pairs[300:]
    ]
    return records, labels


if __name__ == "__main__":
    small, labels = compare(3000)
    large, other = compare(10000)
    assert labels == other
    for k in [1, 10]:
        a, b = small[:, 0] <= k, large[:, 0] <= k
        print("gains losses", k, sum(b & ~a), sum(a & ~b))
        for mask in [b & ~a, a & ~b]:
            i = np.flatnonzero(mask)[0]
            print(labels[i], small[i, 0], large[i, 0])
    evaluate(10000, ROOT / "ex41/model.npz")
