"""Measure assignment of passages with identical marginal evidence."""

from pathlib import Path
import json

import numpy as np

from compiler import MODEL, corpus_digest, encode, split
from grounding import generate
from model import Model

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "samples/whitman.txt"
with np.load(MODEL) as data:
    bank = dict(data)
assert bank["digest"] == corpus_digest(SOURCE, generate())
train, held = split(SOURCE)
dev, train = train[: len(held)], train[len(held) :]
terms = bank["terms"]
E = bank["embedding"]
prior = bank["prior"]
model = Model(bank)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def pairs(rows):
    rng = np.random.default_rng(110)
    blocks = []
    for i, row in enumerate(encode(rows, terms)):
        for j in range(0, len(row) - 31, 32):
            blocks.append((i, row[j : j + 32]))
    for same in [False, True]:
        pool = []
        for i, x in blocks:
            choices = [(k, z) for k, z in blocks if (i == k) == same and x is not z]
            if choices:
                k, z = choices[rng.integers(len(choices))]
                pool.append((i, k, x, z))
        yield "within" if same else "across", pool


def quality(m):
    m = np.asarray(m)
    return dict(
        n=len(m),
        wins=int((m > 1e-10).sum()),
        ties=int((abs(m) <= 1e-10).sum()),
        accuracy=round(float(((m > 1e-10) + 0.5 * (abs(m) <= 1e-10)).mean()), 4),
    )


def compare(rows, score):
    result = {}
    for name, pool in pairs(rows):
        for novel in [False, True]:
            margins = []
            for i, k, x, z in pool:
                a, b = x[:16], z[:16]
                y, w = x[20:], z[20:]
                if novel:
                    seen = np.r_[a, b]
                    y, w = y[~np.isin(y, seen)], w[~np.isin(w, seen)]
                margins.append(score(a, y) + score(b, w) - score(a, w) - score(b, y))
            result[name + ("_novel" if novel else "")] = quality(margins)
    return result


def pool_score(features, weight):
    def vec(a):
        a = a[a != 0]
        return unit(weight[a] @ features[a])

    return lambda a, y: vec(a) @ vec(y)


def record(letter, result):
    folder = ROOT / ("ex110" + letter) if letter else ROOT
    folder.mkdir(exist_ok=True)
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(letter, result)


if __name__ == "__main__":
    record("", compare(dev, pool_score(E, np.ones(len(E)))))

idf = -np.log(prior)


def persistent(shuffle=False):
    """Solve for directions with large lagged covariance at fixed variance."""
    rng = np.random.default_rng(110)
    vec = E * idf[:, None]
    vec[0] = 0
    left, right = [], []
    for row in encode(train, terms):
        blocks = vec[row[: len(row) // 16 * 16]].reshape(-1, 16, E.shape[1]).sum(1)
        if len(blocks) < 2:
            continue
        if shuffle:
            rng.shuffle(blocks)
        left.extend(blocks[:-1])
        right.extend(blocks[1:])
    a, b = np.array(left), np.array(right)
    mean = (a + b).mean(0) / 2
    a, b = a - mean, b - mean
    v = (a.T @ a + b.T @ b) / 2
    c = (a.T @ b + b.T @ a) / 2
    eig, u = np.linalg.eigh(v)
    w = u / np.sqrt(eig + np.trace(v) / len(v) * 0.1)
    values, axes = np.linalg.eigh(w.T @ c @ w)
    return (vec - mean / 16) @ w @ axes[:, ::-1], values[::-1]


def adjacent(rows, score, gap=4, novel=True):
    per = {}
    for i, row in enumerate(encode(rows, terms)):
        length = 28 + gap
        for j in range(0, len(row) - 2 * length + 1, 2 * length):
            a, b = row[j : j + 16], row[j + length : j + length + 16]
            y, w = (
                row[j + length - 12 : j + length],
                row[j + 2 * length - 12 : j + 2 * length],
            )
            if novel:
                seen = np.r_[a, b]
                y, w = y[~np.isin(y, seen)], w[~np.isin(w, seen)]
            per.setdefault(i, []).append(
                score(a, y) + score(b, w) - score(a, w) - score(b, y)
            )
    result = quality(sum(per.values(), []))
    result["macro"] = round(
        float(np.mean([quality(m)["accuracy"] for m in per.values()])), 4
    )
    result["poems"] = len(per)
    return result


def directional():
    # Learn a map from a call to the following pooled response by ridge regression.
    left, right = [], []
    for row in encode(train, terms):
        for j in range(0, len(row) - 31, 4):
            a, y = row[j : j + 16], row[j + 20 : j + 32]
            a, y = a[a != 0], y[y != 0]
            if len(a) and len(y):
                left.append(unit(idf[a] @ E[a]))
                right.append(unit(idf[y] @ E[y]))
    a, b = np.array(left), np.array(right)
    a, b = a - a.mean(0), b - b.mean(0)
    return np.linalg.solve(a.T @ a + np.eye(E.shape[1]) * len(a) / len(E.T), a.T @ b)


def state(a):
    a = np.asarray(a)
    a = a[a != 0]
    return unit(idf[a] @ E[a])


def observations(rows):
    for i, row in enumerate(encode(rows, terms)):
        for j in range(0, len(row) - 31, 32):
            a = row[j : j + 16]
            for k in range(j + 20, j + 32):
                if row[k]:
                    yield i, a, row[max(0, k - 257) : k], row[k]


def steering(rows):
    t = directional()
    # Project to one score per destination. Scale by typical vocabulary spread.
    values = (E * idf[:, None]).T
    names = ["identity", "forward", "reverse", "random_call"]
    losses = []
    for i, a, prefix, y in observations(rows):
        p = model.predict(prefix)
        x = state(a)
        fake = state(encode([rows[(i + 1) % len(rows)][:16]], terms)[0])
        r = np.stack([x, x @ t, x @ t.T, fake @ t]) @ values
        r -= (r @ prior)[:, None]
        r /= np.sqrt((r * r) @ prior)[:, None].clip(1e-8)
        losses.append(
            [
                i,
                int(y in prefix),
                *((np.log2(np.exp(0.1 * r) @ p) - 0.1 * r[:, y] / np.log(2))),
            ]
        )
    data = np.array(losses)
    return {
        name: np.round(
            [
                data[:, k].mean(),
                data[data[:, 1] == 0, k].mean(),
                data[data[:, 1] > 0, k].mean(),
            ],
            5,
        ).tolist()
        for k, name in enumerate(names, 2)
    }


def normalize(r):
    r = r - r @ prior
    return r / np.sqrt((r * r) @ prior).clip(1e-8)


def tilt(p, seen, r, scale=0.1):
    q = p * np.exp(np.clip(scale * r, -30, 30))
    for mask in (seen, ~seen):
        mass = q[mask].sum()
        if mass:
            q[mask] *= p[mask].sum() / mass
    return q


def grouped(rows, operators):
    totals = []
    for i, a, prefix, y in observations(rows):
        p = model.predict(prefix)
        seen = np.zeros(len(E), bool)
        seen[prefix] = True
        vals = [i, seen[y]]
        for m in operators.values():
            r = normalize(state(a) @ m)
            q = tilt(p, seen, r)
            vals.append(np.log2(p[y] / q[y]))
        totals.append(vals)
    data = np.asarray(totals)
    return {
        name: [
            round(float(data[:, k].mean()), 5),
            round(float(data[data[:, 1] == 0, k].mean()), 5),
            round(float(data[data[:, 1] == 1, k].mean()), 5),
        ]
        for k, name in enumerate(operators, 2)
    }


def word_map(shuffle=False, width=16):
    # Estimate excess destination evidence above the average passage.
    rng = np.random.default_rng(110)
    left, right = [], []
    for row in encode(train, terms):
        for j in range(0, len(row) - width - 15, 4):
            left.append(state(row[j : j + width]))
            right.append(row[j + width + 4 : j + width + 16])
    a = np.array(left)
    a -= a.mean(0)
    if shuffle:
        rng.shuffle(a)
    h = np.zeros((len(terms), E.shape[1]))
    for col in np.array(right).T:
        np.add.at(h, col, a)
    c = np.bincount(np.ravel(right), minlength=len(terms))
    h[0] = 0
    return np.linalg.solve(a.T @ a + np.eye(E.shape[1]) * len(a) / E.shape[1], h.T) / (
        c + 32
    )


def steer(prefix, p, m, scale, gap):
    if not scale or len(prefix) < 16 + gap:
        return p
    x = np.asarray(prefix)
    r = normalize(state(x[len(x) - 16 - gap : len(x) - gap]) @ m)
    seen = np.zeros(len(E), bool)
    seen[x[-257:]] = True
    return tilt(p, seen, r, scale)


def rolling(rows, options):
    results = []
    for i, row in enumerate(encode(rows, terms)):
        for j, y in enumerate(row):
            if j and y:
                x = row[:j]
                p = model.predict(x)
                values = [i, y in x[-257:]]
                for m, s, g in options.values():
                    q = steer(x, p, m, s, g)
                    values.extend(
                        [
                            -np.log2(q[y]),
                            int(q.argmax() == y),
                            int((q > q[y]).sum() < 32),
                        ]
                    )
                results.append(values)
    data = np.array(results)
    summary = {}
    for k, name in enumerate(options):
        j = 2 + k * 3
        delta = data[:, j] - data[:, 2]
        poems = np.array(
            [
                [delta[data[:, 0] == i].sum(), (data[:, 0] == i).sum()]
                for i in range(len(rows))
            ]
        )
        draws = poems[
            np.random.default_rng(110).integers(len(rows), size=(5000, len(rows)))
        ].sum(1)
        interval = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
        summary[name] = dict(
            n=len(data),
            bits=round(float(data[:, j].mean()), 5),
            top1=round(float(data[:, j + 1].mean()), 5),
            top32=round(float(data[:, j + 2].mean()), 5),
            absent_delta=round(float(delta[data[:, 1] == 0].mean()), 5),
            delta_interval=interval.round(5).tolist(),
            poems_improved=int((poems[:, 0] < 0).sum()),
        )
    return summary


def generate(prompt, m, scale, seed, n=32):
    ids = list(prompt)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        p = steer(ids, model.predict(ids), m, scale, 4)
        p[ids[-8:]] *= 0.5
        top = np.argsort(-p, kind="stable")[:32]
        ids.append(int(rng.choice(top, p=p[top] / p[top].sum())))
    return np.array(ids[len(prompt) :], dtype=int)


def free(rows, m, scale, name):
    (ROOT / "ex110j").mkdir(exist_ok=True)
    def text(a):
        return " ".join(terms[a])

    scores = [[], []]
    samples = []
    repeats = []
    score = pool_score(E, idf)
    for i, row in enumerate(encode(rows, terms)):
        if len(row) < 80:
            continue
        a, b = row[:20], row[-20:]
        for seed in (97, 110, 111, 112):
            y, w = [generate(x, m, scale, seed) for x in [a, b]]
            for call, response in [(a, y), (b, w)]:
                repeats.append(1 - len(set(zip(response, response[1:]))) / 31)
                samples.append(
                    dict(poem=i, seed=seed, call=text(call), answer=text(response))
                )
            seen = np.r_[a, b]
            for dest, start in zip(scores, [0, 16]):
                u, v = [z[start : start + 16] for z in (y, w)]
                u, v = [z[~np.isin(z, seen)] for z in (u, v)]
                dest.append(score(a, u) + score(b, v) - score(a, v) - score(b, u))
    (ROOT / "ex110j" / f"{name}.json").write_text(json.dumps(samples, indent=2) + "\n")
    return dict(
        first=quality(scores[0]),
        last=quality(scores[1]),
        repeated_bigrams=float(np.mean(repeats)),
    )
