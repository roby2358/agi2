"""Measure the typicality of four cosine scores on frozen ex107 passages."""

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from recognize import BANDS, LABELS, cases, model, summary

POOLS = {"mean": np.mean, "max": np.max}


def windows(rows):
    chunks = np.array(
        [r[len(r) // 2 - 24 : len(r) // 2 + 36] for r in rows if len(r) >= 72]
    )
    return chunks[:, :24], chunks[:, 24:36], chunks[:, 48:]


def features(space, x, y):
    """Return one four-component profile per call and candidate, per pool."""
    out = {name: np.empty((*y.shape[:2], len(space))) for name in POOLS}
    for h, z in enumerate(space):
        for start in range(0, len(x), 64):
            sl = slice(start, start + 64)
            a, b = z[x[sl]], z[y[sl]]
            for name, pool in POOLS.items():
                u = pool(a, axis=-2)[:, None, :]
                v = pool(b, axis=-2)
                norm = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
                out[name][sl, :, h] = (u * v).sum(-1) / np.where(norm == 0, 1, norm)
    return out


def gaussian(x):
    return dict(center=x.mean(0).tolist(), cov=np.cov(x.T).tolist())


def fit(f):
    real = f[:, 0]
    return dict(
        ceiling=float(np.percentile(real.mean(-1), 99)),
        real=gaussian(real),
        random=gaussian(f[:, 1]),
        percentiles=np.percentile(real, np.arange(101), axis=0).tolist(),
    )


def distance(x, g):
    delta = x - g["center"]
    return np.einsum("...i,ij,...j->...", delta, np.linalg.inv(g["cov"]), delta)


def log_density(x, g):
    return -0.5 * (distance(x, g) + np.linalg.slogdet(g["cov"])[1])


def scores(x, profile):
    q = np.array(profile["percentiles"])
    ranks = np.stack(
        [np.interp(x[..., i], col, np.arange(101)) for i, col in enumerate(q.T)],
        axis=-1,
    )
    return dict(
        average=x.mean(-1),
        broad=x[..., 3],
        guarded=x[..., 3] - 3 * (x.mean(-1) > profile["ceiling"]),
        central=(1 - np.abs(ranks - 50) / 50).mean(-1),
        joint=-distance(x, profile["real"]),
        contrast=log_density(x, profile["real"]) - log_density(x, profile["random"]),
    )


def points(v):
    d = v[:, 0, None] - v[:, 1:]
    return (d > 1e-10) + 0.5 * (np.abs(d) <= 1e-10)


def evaluate(f, profile):
    table = scores(f, profile)
    rates = {}
    for name, v in table.items():
        delta = points(v) - points(table["average"])
        rates[name] = dict(
            **summary(v),
            gain_vs_average=delta.mean(0).tolist(),
            paired_se=(delta.std(0) / np.sqrt(len(f))).tolist(),
        )
    return dict(
        metrics=rates,
        centers=f.mean(0).tolist(),
        flagged=(f.mean(-1) > profile["ceiling"]).mean(0).tolist(),
    )


def main():
    from run import load

    terms, e, t = model()
    vocab, rows = load()
    assert terms == ["<unk>", *vocab]
    space = e @ t
    x, y, _ = windows(rows[:90000])
    x, y = x[:12000], y[:12000]
    training = features(space, x, np.stack([y, np.roll(y, 1, axis=0)], axis=1))
    profiles = {name: fit(f) for name, f in training.items()}
    report = dict(bands=BANDS, construction=len(x), profiles=profiles)
    held = rows[90000:]
    x, y = cases(held, terms)[:2]
    candidates = np.concatenate([y, x[:, None, -12:]], axis=1)
    bank = features(space, x, candidates)
    extra, real, later = windows(held)
    others = np.stack([real, np.roll(real, 1, axis=0), later, extra[:, -12:]], axis=1)
    full = features(space, extra, others)
    for label, fset, n, labels in [
        ("selected", bank, len(x), LABELS + ["copy"]),
        ("all", full, len(extra), ["real", "random", "later", "copy"]),
    ]:
        report[label] = dict(n=n, labels=labels)
        for name, f in fset.items():
            r = evaluate(f, profiles[name])
            report[label][name] = r
            for method, row in r["metrics"].items():
                print(label, name, method, np.round(row["rate"], 4))

    def text(row):
        return " ".join(terms[i] for i in row)

    report["examples"] = [
        dict(
            call=text(x[i]),
            answers=list(map(text, candidates[i])),
            features={k: v[i].tolist() for k, v in bank.items()},
        )
        for i in range(5)
    ]
    (ROOT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
