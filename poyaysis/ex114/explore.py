"""Passage-specific value under the frozen ex113 split."""

from probes import passive, profile
from probes import controls, measures
from probes import residual, lexical
import sys, json
from pathlib import Path
import numpy as np
from study import prepare, contexts, candidates, fit, ci, average, unit, lines, tilt
from corpus import H

ROOT = Path(__file__).parent


def report(tag, g, measures):
    dst = ROOT / ("ex114" + tag) if tag else ROOT
    dst.mkdir(exist_ok=True)
    g = np.array(g)
    out = dict(n=len(g), groups=len(set(g)))
    for name, a in measures.items():
        out[name] = ci(average(g, np.asarray(a)))
    (dst / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(tag, out)


def adjust(p, r, budget=0.15, seen=None):
    # Vectorized KL constrained projection, one independent solve per row.
    low = np.zeros((len(p), 1))
    high = low + 1e5
    r = r - r.max(1, keepdims=True)
    if seen is not None:
        for mask in (seen, ~seen):
            r = np.where(mask, r - np.where(mask, r, -np.inf).max(1, keepdims=True), r)
    for _ in range(34):
        mid = (low + high) / 2
        q = p * np.exp((mid * r).clip(-500))
        if seen is None:
            q /= q.sum(1, keepdims=True)
        else:
            for mask in (seen, ~seen):
                mass = (p * mask).sum(1, keepdims=True)
                q *= np.where(
                    mask, mass / (q * mask).sum(1, keepdims=True).clip(1e-300), 1
                )
        cost = (q * np.log((q / p).clip(1e-300))).sum(1, keepdims=True)
        high = np.where(cost > budget, mid, high)
        low = np.where(cost > budget, low, mid)
    return q


def load(external=False):
    train, ind, test, s, t, ids, e, judge = prepare()
    if external:
        from probes import moby

        test = moby()
    m = fit(train, s)
    lookup = {w: j for j, w in enumerate(s["terms"][ids])}
    rows = []
    for g, i, j, line, past, future, shuffle, alt in contexts(test, s, t):
        if external and j % 5:
            continue
        if line[2] not in lookup:
            continue
        p, d = candidates(line[:2], past, s, ids, e, m)
        rows.append(
            (
                g,
                i,
                j,
                lookup[line[2]],
                p,
                d["topic"],
                d["forecast"],
                future[0].mean(0),
                alt[0].mean(0),
                shuffle[0].mean(0),
            )
        )
    return [np.array(col) for col in zip(*rows)], (
        train,
        ind,
        test,
        s,
        t,
        ids,
        e,
        judge,
    )


def run(tag):
    (g, i, j, y, p, topic, r, true, other, shuf), data = load(tag == "j")
    train, ind, test, s, t, ids, e, judge = data
    if tag == "":
        q = adjust(p, r)
        base = adjust(p, topic)
        gains = [((q - p) @ judge * a).sum(1) for a in (true, other, shuf)]
        report(
            tag,
            g,
            dict(
                real=gains[0],
                unrelated=gains[1],
                shuffle=gains[2],
                specific=gains[0] - gains[1],
                local=gains[0] - gains[2],
                vs_topic=((q - base) @ judge * (true - other)).sum(1),
            ),
        )

    elif tag == "a":
        directions = []
        for _, _, poem in train:
            x = lines(poem, s)
            for n in range(16, len(x)):
                directions.append(np.r_[x[n - 1], x[n - 4 : n].mean(0), 1])
        typical = e @ unit(np.mean(directions, 0) @ fit(train, s))
        q = adjust(p, r - typical)
        base = adjust(p, topic)
        report(
            tag,
            g,
            dict(
                specific=((q - p) @ judge * (true - other)).sum(1),
                local=((q - p) @ judge * (true - shuf)).sum(1),
                vs_topic=((q - base) @ judge * (true - other)).sum(1),
                lexical=np.log2(q[np.arange(len(y)), y] / p[np.arange(len(y)), y]),
            ),
        )
    elif tag == "b":
        left = []
        right = []
        for _, _, poem in train:
            x = lines(poem, s)
            for n in range(16, len(x) - 16):
                left.append(np.r_[x[n - 1], x[n - 4 : n].mean(0), 1])
                right.append((x[n + np.array(H)] - x[n - np.array(H)]).mean(0))
        z = np.array(left)
        m = np.linalg.solve(z.T @ z + 3 * np.eye(z.shape[1]), z.T @ right)
        xmap = {k: lines(poem, s) for _, k, poem in test}
        features = np.array(
            [np.r_[xmap[k][n - 1], xmap[k][n - 4 : n].mean(0), 1] for k, n in zip(i, j)]
        )
        q = adjust(p, (features @ m) @ e.T)
        base = adjust(p, topic)
        report(
            tag,
            g,
            dict(
                specific=((q - p) @ judge * (true - other)).sum(1),
                local=((q - p) @ judge * (true - shuf)).sum(1),
                vs_topic=((q - base) @ judge * (true - shuf)).sum(1),
                lexical=np.log2(q[np.arange(len(y)), y] / p[np.arange(len(y)), y]),
            ),
        )
    elif tag == "c":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        q = adjust(p, residual(train, s, e, r))
        diff = (q - p) @ judge
        report(
            tag,
            g,
            dict(
                original=(diff * true).sum(1),
                after_removal=(diff * fresh).sum(1),
                unrelated=(diff * other).sum(1),
                direct_overlap=((q - p) * hits).sum(1),
                visible_mass=((q - p) * seen).sum(1),
            ),
        )
    elif tag == "d":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        q = adjust(p, residual(train, s, e, r))
        diff = (q - p) @ judge
        same, unrelated = controls(test, s, t, ids, i, j)
        report(
            tag,
            g,
            dict(
                local=(diff * (fresh - same)).sum(1),
                specific=(diff * (fresh - unrelated)).sum(1),
                vs_topic=(((q - adjust(p, topic)) @ judge) * (fresh - same)).sum(1),
            ),
        )
    elif tag == "e":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        same, unrelated = controls(test, s, t, ids, i, j)
        delta = residual(train, s, e, r)
        q = adjust(p, delta, seen=seen)
        out = measures(q, p, y, judge, fresh - same)
        out["vs_free"] = (((q - adjust(p, delta)) @ judge) * (fresh - same)).sum(1)
        report(tag, g, out)
    elif tag == "f":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        same, unrelated = controls(test, s, t, ids, i, j)
        delta = residual(train, s, e, r)
        out = {}
        for cost in (0.005, 0.02, 0.05, 0.15):
            q = adjust(p, delta, cost)
            out.update(
                {
                    str(cost) + "_" + k: v
                    for k, v in measures(q, p, y, judge, fresh - same).items()
                }
            )
        report(tag, g, out)
    elif tag == "g":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        same, unrelated = controls(test, s, t, ids, i, j)
        delta = residual(train, s, e, r)
        centers = np.array(
            [
                unit(x[n - 4 : n].mean(0))
                for _, _, poem in train
                for x in [lines(poem, s)]
                for n in range(16, len(x))
            ]
        )
        center = e @ unit(centers.mean(0))
        base = adjust(p, topic - center, 0.02)
        q = adjust(p, delta, 0.02)
        out = measures(q, base, y, judge, fresh - same)
        out["topic_bits"] = measures(base, p, y, judge, fresh - same)["bits"]
        out["topic_gain"] = measures(base, p, y, judge, fresh - same)["gain"]
        report(tag, g, out)
    elif tag == "h":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        same, unrelated = controls(test, s, t, ids, i, j)
        base = adjust(p, passive(train, s, e, topic), 0.02)
        out = {}
        for mode in ("contrast", "recency", "persistent"):
            r = profile(test, s, e, i, j, mode)
            q = adjust(p, r if mode == "contrast" else passive(train, s, e, r), 0.02)
            out.update(
                {
                    mode + "_" + k: v
                    for k, v in measures(q, base, y, judge, fresh - same).items()
                }
            )
        report(tag, g, out)
    elif tag == "i":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        same, unrelated = controls(test, s, t, ids, i, j)
        r = passive(train, s, e, topic)
        q = adjust(p, r, 0.02)
        rng = np.random.default_rng(114)
        swap = np.array([rng.choice(np.flatnonzero(g != group)) for group in g])
        table = {k: lines(poem, s) for _, k, poem in test}
        old = passive(
            train,
            s,
            e,
            np.array([unit(table[k][n - 16 : n - 12].mean(0)) for k, n in zip(i, j)])
            @ e.T,
        )
        out = {}
        for name, z in [("unrelated", r[swap]), ("earlier", old)]:
            b = adjust(p, z, 0.02)
            out.update(
                {
                    name + "_" + k: v
                    for k, v in measures(q, b, y, judge, fresh - same).items()
                }
            )
        report(tag, g, out)
    elif tag == "j":
        hits, fresh, seen, last = lexical(test, s, t, ids, i, j)
        same, unrelated = controls(test, s, t, ids, i, j)
        delta = residual(train, s, e, r)
        base = adjust(p, passive(train, s, e, topic), 0.02)
        q = adjust(p, delta, 0.02)
        out = {}
        for label, a, b in [
            ("passive", base, p),
            ("forecast", q, p),
            ("vs_passive", q, base),
        ]:
            out.update(
                {
                    label + "_" + k: v
                    for k, v in measures(a, b, y, judge, fresh - same).items()
                }
            )
        report(tag, g, out)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "")
