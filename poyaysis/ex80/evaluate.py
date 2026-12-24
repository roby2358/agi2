"""Replay the frozen settings. Only this step scores the two reserved streams."""

from pathlib import Path
import json
import numpy as np
from refine import data, metrics, apply, fit
from forest import enriched
from sweep import run


def read(file):
    return json.loads(Path(file + ".json").read_text())


def ensemble(name, dataset):
    config = read(name)["best"]
    ids, x, p, _ = enriched(dataset)
    total = np.zeros_like(p)
    rows = np.arange(len(ids))
    with np.load(f"build/{name}.npz") as f:
        for i in range(config["rounds"]):
            indices = f[f"roots{i}"][ids]
            nodes = f[f"nodes{i}"]
            while True:
                col = nodes[indices, 0].astype(int)
                active = rows[(indices >= 0) & (col >= 0)]
                if not len(active):
                    break
                current = indices[active]
                right = x[active, col[active]] > nodes[current, 1]
                indices[active] = nodes[current, 2 + right.astype(int)]
            take = (indices >= 0) & (col == -1)
            total[take] += f[f"mean{i}"][indices[take]]
            total[~take] += p[~take]
    return p * (1 - config["alpha"]) + total * (config["alpha"] / config["rounds"])


def margin(p):
    best = np.partition(p, -2, axis=1)[:, -2:]
    return best[:, 1] - best[:, 0]


def quality(pred, q, base):
    same = pred.argmax(1) == q.argmax(1)
    delta = same.astype(int) - base
    per_seq = delta.reshape(-1, 64).mean(1)
    rng = np.random.default_rng(800)
    interval = np.quantile(
        rng.choice(per_seq, (2000, len(per_seq))).mean(1), [0.025, 0.975]
    )
    return dict(
        **metrics(pred, q),
        changed=int((~same).sum()),
        fixed=int((delta > 0).sum()),
        broken=int((delta < 0).sum()),
        paired_gain95=interval.tolist(),
    )


def policy():
    # Stop on a sufficiently decisive winner. Set cutoffs only on the selection stream.
    d = np.load("build/select.npz")
    gold = d["ref"].reshape(-1, 384).argmax(1)
    stages = []
    for pair in [(3, 4), (7, 16), (12, 256), (20, 65536), (24, 16777216)]:
        p = run(pair, d["ids"])
        wrong = p.argmax(1) != gold
        cutoff = float(margin(p)[wrong].max()) if wrong.any() else -1.0
        stages.append([pair, cutoff])
    return stages


def main():
    selection = read("settings")
    initial = read("selection")["best"]
    original = (1, 1, 1)
    first = fit(data("fit", original))
    for name in ("hard", "vote"):
        cfg = read(name)
        val = data("select", cfg["setting"])
        m = metrics(ensemble(name, val), val[3])
        assert abs(m["agreement"] - cfg["best"]["agreement"]) < 1e-12, (m, cfg["best"])
    stages = policy()
    result = {"policy": stages}
    for split in ("test", "stress"):
        raw = data(split, original)
        q = raw[3]
        base = (raw[2].argmax(1) == q.argmax(1)).astype(int)
        stats = {}

        def record(label, p):
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6, rtol=0)
            stats[label] = quality(p, q, base)
            print(split, label, stats[label]["agreement"], flush=True)

        record("ex79", raw[2])
        record(
            "first_repairs", apply(raw, first, initial["budget"], initial["alpha"])[0]
        )
        for name in ("hard", "vote"):
            d = data(split, selection[name]["setting"])
            record(name + "_before", d[2])
            record(name + "_rules", ensemble(name, d))
        tokens = raw[0].reshape(-1, 64)
        record("numeric_hard", run((20, 1), tokens))
        pending = np.ones(len(q), bool)
        out = np.empty_like(q)
        counts = []
        for pair, cutoff in stages:
            p = run(pair, tokens)
            record("digits_%d_votes_%d" % tuple(pair), p)
            take = pending & ((margin(p) > cutoff) if pair != stages[-1][0] else True)
            out[take] = p[take]
            counts.append(int(take.sum()))
            pending[take] = False
        record("adaptive", out)
        result[split] = dict(counts=counts, results=stats)
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
