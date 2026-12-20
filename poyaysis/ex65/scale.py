"""Run the complete five-width comparison with bounded scratch space."""

import ctypes
import json
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from run import HERE, data, extract, fcluster, linkage, np, sanity
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def prepare(ids, gram):
    size = len(ids)
    rank = np.zeros((5, size), np.int32)
    coef = np.zeros((5, size, 8, 16))
    bound = np.zeros((5, size))
    errors = np.full((5, size), np.nan)
    for i, w in enumerate(ids):
        g = gram[np.ix_(w, w)]
        for n in range(5):
            result = extract(g, n + 1)
            if result is None:
                continue
            errors[n, i], a = result
            r = a.shape[1]
            rank[n, i] = r
            coef[n, i, :r, : 16 - n] = a.T
            bound[n, i] = np.linalg.norm(a, 2) ** 2 / np.sqrt(r)
    return rank, coef, bound, errors


def compare(lib, ids, gram, rank, coef, bound):
    size = len(ids)
    assert all(a.flags.c_contiguous for a in (ids, gram, rank, coef, bound))
    assert (
        ids.dtype == rank.dtype == np.int32
        and gram.dtype == coef.dtype == bound.dtype == np.float64
    )
    func = lib.compare
    func.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 7
    func.restype = None

    def block(start):
        end = min(size, start + 16)
        table = np.empty((len(gram), 16))
        scores = np.zeros((5, end - start, size))
        func(
            start,
            end,
            size,
            len(gram),
            *[a.ctypes.data for a in (ids, gram, rank, coef, bound, table, scores)],
        )
        assert scores.max() < 1 + 1e-7
        found = []
        for s in scores:
            i, j = np.nonzero(s >= 0.69999999)
            found.append(
                (
                    (i + start).astype(np.int32),
                    j.astype(np.int32),
                    np.minimum(1, s[i, j]),
                )
            )
        return found

    with ThreadPoolExecutor(max_workers=12) as pool:
        blocks = list(pool.map(block, range(size - 16, -1, -16)))
    for n in range(5):
        yield [np.concatenate(arr) for arr in zip(*(b[n] for b in blocks))]


def cluster(edges, rank, errors, n):
    i, j, s = edges
    size = len(rank)
    # Every merge up to the widest cut lies within one connected component.
    _, component = connected_components(
        coo_matrix((s, (i, j)), shape=(size, size)), directed=False
    )
    perm = np.argsort(component[i])
    stops = np.flatnonzero(np.diff(component[i[perm]])) + 1
    thresholds = [0.70, 0.80, 0.85, 0.90, 0.95]
    counts = dict.fromkeys(map(str, thresholds), 0)
    repeated = []
    clusters = int(np.count_nonzero(rank))
    for subset in np.split(perm, stops):
        if not len(subset):
            continue
        ix = np.union1d(i[subset], j[subset])
        m = len(ix)
        a = np.searchsorted(ix, j[subset]).astype(np.int64)
        b = np.searchsorted(ix, i[subset])
        dist = np.ones(m * (m - 1) // 2)
        dist[m * a - a * (a + 1) // 2 + b - a - 1] = 1 - s[subset]
        tree = linkage(dist, method="complete")
        del dist
        for threshold in thresholds:
            labels = fcluster(tree, 1 - threshold, criterion="distance")
            groups = {}
            for v, l in zip(ix.tolist(), labels):
                groups.setdefault(l, []).append(v)
            multi = [g for g in groups.values() if g[0] // 4 != g[-1] // 4]
            counts[str(threshold)] += len(multi)
            if threshold == 0.90:
                repeated.extend(multi)
                clusters -= m - len(groups)
    repeated.sort()
    covered = [v for g in repeated for v in g]
    different = np.flatnonzero(i // 4 != j // 4)
    best = {}
    if len(different):
        t = different[np.argmax(s[different])]
        best = {"best_pair": [int(j[t]), int(i[t])], "best_cosine": float(s[t])}
    return dict(
        width=n,
        thresholds=counts,
        candidates=int(np.count_nonzero(rank)),
        median_error=float(np.nanmedian(errors)),
        ranks=np.bincount(rank[rank > 0]).tolist(),
        clusters=clusters,
        repeated=len(repeated),
        covered=len(covered),
        stories=len({i // 4 for i in covered}),
        recurrent_groups=repeated,
        **best,
    )


def trial(lib, stories, gram, seed):
    rng = np.random.default_rng(seed)
    group = stories if seed is None else [rng.permutation(s) for s in stories]
    windows = np.random.default_rng(590)
    ids = np.array(
        [
            s[j : j + 16]
            for s in group
            for a in np.array_split(np.arange(len(s)), 4)
            for j in [windows.integers(a[0], a[-1] - 14)]
        ],
        dtype=np.int32,
    )
    assert len(ids) % 16 == 0
    rank, coef, bound, errors = prepare(ids, gram)
    print(seed, "candidates", np.count_nonzero(rank, axis=1), flush=True)
    best = np.zeros(len(ids), int)
    stats = []
    for n, edges in enumerate(compare(lib, ids, gram, rank, coef, bound)):
        row = cluster(edges, rank[n], errors[n], n + 1)
        for g in row["recurrent_groups"]:
            best[g] = n + 1
        stats.append(row)
        print(seed, n + 1, len(edges[0]), row["repeated"], row["covered"], flush=True)
    return {
        "widths": stats,
        "longest": np.bincount(best, minlength=6).tolist(),
        "selected": best.tolist(),
    }, ids


def run():
    lib = ctypes.CDLL(sys.argv[1])
    checks = sanity()
    tok, x, parts, rows = data()
    gram = x @ x.T
    pilot = json.loads((HERE / "pilot.json").read_text())
    start = time.monotonic()
    results = {}
    for seed in [None, 610, 611, 612]:
        name = str(seed or "intact")
        small, _ = trial(lib, parts[0], gram, seed)
        ref = pilot["runs"][name]
        assert small["selected"] == ref["selected"]
        for a, b in zip(small["widths"], ref["widths"]):
            assert a["thresholds"] == b["thresholds"], (
                a["thresholds"],
                b["thresholds"],
            )
            assert sorted(a["recurrent_groups"]) == sorted(b["recurrent_groups"])
        print(name, "pilot passed", flush=True)
        result, ids = trial(lib, parts[0] + parts[1], gram, seed)
        if seed is None:
            for row in result["widths"]:
                row["best_text"] = [
                    tok.decode(ids[i].tolist()) for i in row["best_pair"]
                ]
        results[name] = result
        print(name, "finished", time.monotonic() - start, flush=True)
        (HERE / "progress.json").write_text(json.dumps(results))
    report = {
        "rows": rows["discovery"] + rows["fit"],
        "checks": checks,
        "runs": results,
        "seconds": time.monotonic() - start,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (HERE / "results.json").write_text(json.dumps(report) + "\n")
    (HERE / "progress.json").unlink()


if __name__ == "__main__":
    run()
