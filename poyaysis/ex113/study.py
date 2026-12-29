"""Prefix-only directions. Keep matched diagnostic menus separate from generation."""

import json
import numpy as np
from corpus import H, ROOT, split, spaces, unit


def lines(p, s):
    return np.array([unit(s["e"][s["enc"](line)].sum(0)) for line in p])


def fit(train, s):
    a = []
    b = []
    for _, _, p in train:
        x = lines(p, s)
        for j in range(4, len(x) - 16):
            a.append(np.r_[x[j - 1], x[j - 4 : j].mean(0), 1])
            b.append(x[j + np.array(H)].mean(0))
    z = np.array(a)
    return np.linalg.solve(z.T @ z + 3 * np.eye(z.shape[1]), z.T @ b)


def prepare():
    train, ind, test = split()
    s, t = spaces(train), spaces(ind)
    ids = np.array([i for i, w in enumerate(s["terms"]) if i and w in t["ix"]])
    e = s["e"][ids]
    judge = t["e"][t["enc"](s["terms"][ids])]
    return train, ind, test, s, t, ids, e, judge


def contexts(test, s, t):
    rng = np.random.default_rng(113)
    eligible = [(g, i, p, lines(p, s), lines(p, t)) for g, i, p in test if len(p) >= 33]
    for g, i, p, x, y in eligible:
        shuffle = rng.permutation(len(y))
        others = [b for h, _, _, _, b in eligible if h != g]
        for j in range(16, len(p) - 16):
            if len(p[j]) < 3:
                continue
            alt = others[rng.integers(len(others))]
            middle = rng.integers(16, len(alt) - 16)
            offsets = np.array([H, [-k for k in H]])
            yield (
                g,
                i,
                j,
                p[j],
                x[j - 16 : j],
                y[j + offsets],
                y[shuffle[j + offsets]],
                alt[middle + offsets],
            )


def tilt(p, r):
    r = r - r.mean()
    if np.ptp(r) < 1e-10:
        return p
    low = 0.0
    high = 1e5
    for _ in range(35):
        mid = (low + high) / 2
        q = p * np.exp((mid * (r - r.max())).clip(-500))
        q /= q.sum()
        if q @ np.log(q / p) > 0.15:
            high = mid
        else:
            low = mid
    return q


def candidates(prefix, past, s, ids, e, m):
    prev = s["enc"](prefix)[-1]
    prior = s["p"][ids]
    f = s["pairs"][prev, ids] + 16 * prior
    p = f / f.sum()
    topic = unit(past[-4:].mean(0))
    pred = unit(np.r_[past[-1], past[-4:].mean(0), 1] @ m)
    # Cue features present earlier and weak in the last two lines.
    old = past[:-2].mean(0).clip(0)
    open_cue = unit(old * (1 - np.abs(past[-2:]).max(0)))
    return p, dict(
        topic=e @ topic, forecast=e @ pred, commit=e @ unit(pred + 0.5 * open_cue)
    )


def ci(x):
    x = np.array(x)
    boot = np.random.default_rng(113).choice(x, (5000, len(x))).mean(1)
    return np.round([x.mean(), *np.percentile(boot, [2.5, 97.5])], 6).tolist()


def average(groups, x):
    return np.stack([x[groups == g].mean(0) for g in np.unique(groups)])


def run():
    train, ind, test, s, t, ids, e, judge = prepare()
    m = fit(train, s)
    lookup = {w: j for j, w in enumerate(s["terms"][ids])}
    freq = np.log(s["f"][ids])
    grammar = s["grammar"][ids]
    groups = []
    scores = []
    choices = []
    samples = []
    for g, i, j, line, past, future, shuffle, alt in contexts(test, s, t):
        if line[2] not in lookup:
            continue
        j0 = lookup[line[2]]
        p, directions = candidates(line[:2], past, s, ids, e, m)
        topic = directions["topic"]
        dist = (
            (freq - freq[j0]) ** 2
            + 2 * (1 - grammar @ grammar[j0])
            + 4 * (topic - topic[j0]) ** 2
        )
        dist[j0] = np.inf
        match = np.argsort(dist)[:7]
        options = np.r_[j0, match]
        matrices = np.array([future, shuffle, alt]) @ judge[options].T
        diff = matrices[..., 0, None] - matrices[..., 1:]
        rank = ((diff > 1e-10) + 0.5 * (abs(diff) <= 1e-10)).mean(-1)
        scores.append(rank[:, 0] - rank[:, 1])
        groups.append(g)
        # Evaluate distributions on the complete shared lexicon; the actual
        # word and alternatives enter only the evaluator.
        payoff = judge @ future[0].mean(0)
        backward = judge @ future[1].mean(0)

        def percentile(v):
            order = np.argsort(v)
            return (
                np.searchsorted(v[order], v, "left")
                + np.searchsorted(v[order], v, "right")
            ) / (2 * len(v))

        advantage = percentile(payoff) - percentile(backward)
        row = []
        sample = []
        for name, r in [("fluency", np.log(p)), *directions.items()]:
            q = p if name == "fluency" else tilt(p, r)
            margin = r[j0] - r[match]
            agree = np.mean((margin > 1e-10) + 0.5 * (abs(margin) <= 1e-10))
            final = np.log(q[j0]) - np.log(q[match])
            row.append(
                [
                    payoff.max() - q @ payoff,
                    agree,
                    float((margin >= -1e-10).all()),
                    q @ advantage,
                    q @ np.log(q / p),
                    np.mean((final > 1e-10) + 0.5 * (abs(final) <= 1e-10)),
                    float((final >= -1e-10).all()),
                    advantage[q.argmax()],
                ]
            )
            sample.append(s["terms"][ids[q.argmax()]])
        choices.append(row)
        if len(samples) < 15:
            samples.append([i, j, *line[:3], *sample])
    g = np.array(groups)
    sig = average(g, np.array(scores))
    decision = average(g, np.array(choices))
    result = dict(groups=len(sig), cases=len(g), lexicon=len(ids), horizons=H)
    for k, x in dict(
        real=sig[:, 0],
        shuffled=sig[:, 1],
        other=sig[:, 2],
        vs_shuffle=sig[:, 0] - sig[:, 1],
        vs_other=sig[:, 0] - sig[:, 2],
    ).items():
        result[k] = dict(curve=[ci(z) for z in x.T], aggregate=ci(x.mean(1)))
    methods = ["fluency", "topic", "forecast", "commit"]
    for i, name in enumerate(methods):
        result[name] = dict(means=decision[:, i].mean(0).round(6).tolist())
        for b in (0, 1):
            result[name]["vs_" + methods[b]] = [
                ci(z) for z in (decision[:, i] - decision[:, b]).T
            ]
    result["samples"] = samples
    result["splits"] = [[i for _, i, _ in part] for part in (train, ind, test)]
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(len(g), len(sig), len(ids))
    for name in ("real", "shuffled", "other", "vs_shuffle", "vs_other"):
        print(name, result[name]["aggregate"])
    for name in methods:
        print(name, result[name]["means"])


if __name__ == "__main__":
    run()
