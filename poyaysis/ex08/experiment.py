# /// script
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
import os

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from domains import N, REL, ROLES, world, encode
from embeddings import features, embed
from operators import fit
from intertwining import gram, mapped, procrustes, constraint
from evaluation import score, error, unit

OUT = Path(__file__).parent / "results"


def diagnostic(a, x, y):
    h = np.kron(a, np.eye(a.shape[1]))
    dof = []
    for i in range(len(x) + 1):
        s = np.linalg.svd(h, compute_uv=False)
        dof.append(h.shape[1] - int((s > s[0] * 1e-7).sum()))
        if i < len(x):
            h = np.vstack([h, constraint(x[i], y[i])])
    return dof


def demo(e, t, graph, labels, pred, y, query, truth):
    for name, r in zip(REL, labels):
        u, v = graph[r].T
        mask = np.bincount(u, minlength=N)[u] == 1
        if mask.any():
            print(
                f"{name:10} in-sample top-1 {score(e[u[mask]] @ t[r].T, e, v[mask])[0]:.2%}"
            )
    for i, j in zip(query, (unit(pred) @ unit(y).T).argmax(1)):
        print(
            f"{ROLES[i][0]:15} -> {ROLES[np.argsort(truth)[j]][1]:16} expected {ROLES[i][1]}"
        )


def trial(seed, quick=False):
    rng = np.random.default_rng(seed)
    edges = world(rng)
    p, q = rng.permutation(N), rng.permutation(N)
    l, m = rng.permutation(len(REL)), rng.permutation(len(REL))
    graph = encode(edges, p, l, rng)
    raw = features(graph)
    _, inv, cnt = np.unique(raw, axis=0, return_inverse=True, return_counts=True)
    eligible = cnt[inv.ravel()[p]] == 1
    x = embed(raw)
    anchors = np.arange(N) if quick else rng.permutation(N)
    wrong = rng.permutation(len(REL))
    while np.any(wrong == np.arange(len(REL))):
        wrong = rng.permutation(len(REL))
    rows, dofs = [], []
    for noise in [0] if quick else [0, 0.05, 0.1, 0.2, 0.3]:
        gy = encode(edges, q, m, rng, noise)
        y = embed(features(gy))
        for k in [8] if quick else [4, 8, 12, 16]:
            if min(x.shape[1], y.shape[1]) < k:
                continue
            ex, ey = x[:, :k], y[:, :k]
            tx, ty = fit(ex, graph), fit(ey, gy)
            # Put operators in source label order using supplied pairings.
            ty = ty[m[np.argsort(l)]]
            g, bad = gram(tx, ty), gram(tx, ty[wrong])
            for n in [3] if quick else [1, 2, 3, 5, 8, 12, 16]:
                s = anchors[:n]
                query = np.setdiff1d(np.flatnonzero(eligible), s)
                a, b = ex[p[s]], ey[q[s]]
                if n == 3 and noise == 0:
                    dofs.append([seed, k, *diagnostic(a, tx[l], ty[l])])
                methods = dict(
                    A=None,
                    B=np.linalg.lstsq(a, b, rcond=1e-10)[0].T,
                    C=procrustes(a, b, rng),
                    D=mapped(a, b, g),
                    E=mapped(a, b, bad),
                )
                for method, f in methods.items():
                    if f is None:
                        pred = ey[rng.permutation(N)[p[query]]]
                        err = ""
                    else:
                        pred = ex[p[query]] @ f.T
                        err = error(f, tx, ty)
                    metrics = score(pred, ey, q[query])
                    rows.append([seed, noise, k, n, method, len(query), *metrics, err])
                    if quick and method == "D":
                        demo(ex, tx, graph, l, pred, ey, query, q)
                        left = f @ tx[l[0]] @ ex[p[7]]
                        right = ty[l[0]] @ f @ ex[p[7]]
                        print("Governor 1 path cosine", unit(left) @ unit(right))
                        for path in [left, right]:
                            j = (unit(ey) @ unit(path)).argmax()
                            print("Path endpoint", ROLES[np.argsort(q)[j]][1])
    return rows, dofs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.trials:
        rows, dofs = trial(0, True)
        for row in rows:
            print(row[4], "top-1 %.3f top-3 %.3f MRR %.3f" % tuple(row[6:9]))
        print("Remaining dimensions", dofs[0][2:])
    else:
        OUT.mkdir(exist_ok=True)
        with (
            ProcessPoolExecutor(args.workers) as pool,
            (OUT / "scores.csv").open("w") as sf,
            (OUT / "dimensions.csv").open("w") as df,
        ):
            scores, dims = csv.writer(sf), csv.writer(df)
            scores.writerow(
                "seed noise k anchors method count top1 top3 mrr error".split()
            )
            dims.writerow(["seed", "k", "anchors", *REL])
            for rows, dofs in pool.map(trial, range(args.trials)):
                scores.writerows(rows)
                dims.writerows(dofs)
        from plots import plot

        plot(OUT)
