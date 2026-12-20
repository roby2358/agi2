"""Test the frozen models on the same fresh story prefixes."""

import json
import time
from spans import HERE, corpus, features, span_features, np
from ex67.build import CACHE
from select_heads import WIDTHS
from study import scores, compare


def evaluate(stories, x, a, w):
    source = np.concatenate([s[:-1] for s in stories])
    target = np.concatenate([s[1:] for s in stories])
    parts = []
    assert len(a) == len(target)
    for start in range(0, len(a), 4096):
        rows = slice(start, start + 4096)
        t = target[rows]
        z = np.column_stack((np.ones(len(t)), x[source[rows]], a[rows]))
        p = z @ w
        actual = p[np.arange(len(t)), t]
        err = 1 + np.einsum("ij,ij->i", p, p) - 2 * actual
        rank = (p > actual[:, None]).sum(1)
        for i in np.flatnonzero((p == actual[:, None]).sum(1) > 1):
            rank[i] += np.sum(p[i, : t[i]] == actual[i])
        parts.append(np.column_stack((err, rank == 0, rank < 5, np.ones(len(t)))))
    return np.add.reduceat(
        np.vstack(parts),
        np.r_[0, np.cumsum([len(s) - 1 for s in stories])[:-1]],
        axis=0,
    )


def load_inputs():
    _, x, sets, ids = corpus()
    assert ids == json.loads((HERE / "splits.json").read_text())
    orders = json.loads((HERE / "choices.json").read_text())
    specs = json.loads((HERE / "pool.json").read_text())
    return x, sets, orders, specs


def score():
    start = time.monotonic()
    x, (_, _, test), orders, specs = load_inputs()
    u = np.load(CACHE / "u.npy")
    uni = features(test, x, u)
    multi = span_features(test, x, specs)
    np.save(CACHE / "test_uni.npy", uni)
    np.save(CACHE / "test_span.npy", multi)
    a = np.column_stack((uni, multi))
    results = {}
    paired = {}
    with np.load(CACHE / "readouts.npz") as weights:
        for method in ("uni", "mixed"):
            for n in WIDTHS:
                name = f"{method}_{n}"
                ids = orders[method]["order"][:n]
                st = evaluate(test, x, a[:, ids], weights[name])
                paired[name] = st
                results[name] = scores(st)
                print(name, results[name], flush=True)
    intervals = {}
    for n in WIDTHS:
        comparisons = [f"uni_{n}"]
        if n > 12:
            comparisons.append(f"mixed_{n // 2}")
        intervals[str(n)] = {
            key: compare(paired[f"mixed_{n}"], paired[key]) for key in comparisons
        }
    np.savez_compressed(HERE / "paired.npz", **paired)
    (HERE / "results.json").write_text(
        json.dumps(
            {
                "metrics": results,
                "intervals": intervals,
                "seconds": time.monotonic() - start,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    score()
