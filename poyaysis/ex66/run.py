"""Width sweep for frozen rank-one heads. Run after prepare.py and choose.py."""

import json
import resource
import time

from candidates import HERE, corpus, np
from prepare import CACHE, chunks, features
from select_heads import WIDTHS, refit
from study import compare, evaluate, fit, scores

from ex60.block import norm

METHODS = ("structural", "incremental")


def effective(g):
    eig = np.linalg.eigvalsh(g)
    p = eig[eig > 0] / eig.sum()
    return float(np.exp(-p @ np.log(p)))


def empirical_rank(g):
    return effective(g[1:, 1:] - np.outer(g[1:, 0], g[0, 1:]) / g[0, 0])


def representations(h, a, orders, u):
    yield "norm", norm(h)
    for method in METHODS:
        lifted = np.zeros_like(h)
        last = 0
        for width in WIDTHS:
            ix = orders[method][last:width]
            lifted += a[:, ix] @ u[:, ix].T
            yield method + "_avg_" + str(width), norm(h + lifted / width)
            last = width


def averaged(train, x, u, orders):
    moments = {}
    times = {}
    for h, a, t in chunks(train, x, np.load(CACHE / "fit.npy", mmap_mode="r")):
        start = time.monotonic()
        for key, y in representations(h, a, orders, u):
            z = np.column_stack((np.ones(len(y)), y))
            if key not in moments:
                moments[key] = (np.zeros((65, 65)), np.zeros((len(x), 65)))
            g, b = moments[key]
            g += z.T @ z
            np.add.at(b, t, z)
            times[key] = times.get(key, 0) + time.monotonic() - start
            start = time.monotonic()
    return {
        k: (fit((g, b.T)), empirical_rank(g)) for k, (g, b) in moments.items()
    }, times


def run():
    start = time.monotonic()
    _, x, (train, selection, test), rows, pool, u = corpus()
    assert rows == json.loads((HERE / "splits.json").read_text())
    orders = json.loads((HERE / "choices.json").read_text())
    d = np.load(CACHE / "stats.npz")
    u = u[:, orders["pool_indices"]]
    assert np.allclose(u, d["u"])
    g, b = d["fit_g"], d["fit_b"]
    v, h = d["val_g"], d["val_b"]
    assert g[0, 0] == sum(len(s) - 1 for s in train)
    assert v[0, 0] == sum(len(s) - 1 for s in selection)
    models, train_times = averaged(train, x, u, orders)
    print("averaged", time.monotonic() - start, flush=True)
    models["raw"] = (refit((g, b), (v, h), [])[0], empirical_rank(g[:65, :65]))
    geometry = {}
    for method in METHODS:
        for width in WIDTHS:
            ix = orders[method][:width]
            idx = np.r_[np.arange(65), 65 + np.array(ix)]
            key = method + "_cat_" + str(width)
            w, loss = refit((g, b), (v, h), ix)
            assert abs(loss - orders[method + "_loss"][WIDTHS.index(width)]) < 1e-10
            sub = g[np.ix_(idx, idx)]
            models[key] = (w, empirical_rank(sub))
            centered = sub[65:, 65:] - np.outer(sub[65:, 0], sub[0, 65:]) / sub[0, 0]
            corr = centered / np.sqrt(
                np.outer(centered.diagonal(), centered.diagonal())
            )
            cos = (u[:, ix].T @ u[:, ix]) ** 2
            geometry[key] = {
                "head_effective_rank": effective(centered),
                "mean_abs_correlation": float(
                    np.abs(corr[np.triu_indices(width, 1)]).mean()
                ),
                "mean_projector_cosine": float(cos[np.triu_indices(width, 1)].mean()),
                "max_projector_cosine": float(np.triu(cos, 1).max()),
            }
    best = min(
        geometry,
        key=lambda key: orders[key.split("_")[0] + "_loss"][
            WIDTHS.index(int(key.split("_")[-1]))
        ],
    )
    name, _, width = best.split("_")
    np.savez_compressed(
        HERE / "model.npz", u=u[:, orders[name][: int(width)]], w=models[best][0]
    )
    np.savez(CACHE / "decoders.npz", **{k: w for k, (w, r) in models.items()})
    frozen = time.monotonic()
    print("frozen", best, frozen - start, flush=True)
    a = features(test, x, u)
    inp = x[np.concatenate([s[:-1] for s in test])]
    cuts = np.cumsum([len(s) - 1 for s in test])[:-1]
    metrics = {}
    per_story = {}

    def score(key, z):
        w, rank = models[key]
        # ex62 drops the unscored final vector from each full story.
        rows, _ = evaluate(
            [np.vstack((part, part[-1])) for part in np.split(z, cuts)], test, w
        )
        per_story[key] = rows
        metrics[key] = dict(
            **scores(rows), rank=rank, features=z.shape[1], decoder_bytes=w.nbytes
        )
        print(key, metrics[key], flush=True)

    score("raw", inp)
    for key, y in representations(inp, a.astype(float), orders, u):
        score(key, y)
    for method in METHODS:
        for width in WIDTHS:
            score(
                method + "_cat_" + str(width),
                np.column_stack((inp, a[:, orders[method][:width]])),
            )
    intervals = {}
    for key, st in per_story.items():
        if key in ("norm", "raw"):
            continue
        method, mode, n = key.split("_")
        other = "structural" if method == "incremental" else "incremental"
        references = ["norm" if mode == "avg" else "raw", f"{method}_{mode}_12"]
        if n != "12":
            references.append(f"{method}_{mode}_{int(n) // 2}")
        if method == "incremental":
            references.append(f"{other}_{mode}_{n}")
        if mode == "cat":
            references.append(f"{method}_avg_{n}")
        intervals[key] = {
            r: compare(st, per_story[r]) for r in set(references) if key != r
        }
    np.savez_compressed(HERE / "paired.npz", **per_story)
    report = {
        "metrics": metrics,
        "intervals": intervals,
        "geometry": geometry,
        "chosen": best,
        "eligible": len(pool),
        "diverse": u.shape[1],
        "prepare_seconds": float(d["seconds"]),
        "prepare_mib": float(d["mib"]),
        "selection_seconds": orders["seconds"],
        "fit_seconds": frozen - start,
        "test_and_bootstrap_seconds": time.monotonic() - frozen,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "average_training_times": train_times,
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
