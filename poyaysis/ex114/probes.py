import numpy as np
from study import lines, unit, fit
from corpus import H


def residual(train, s, e, r):
    directions = []
    for _, _, poem in train:
        x = lines(poem, s)
        for n in range(16, len(x)):
            directions.append(np.r_[x[n - 1], x[n - 4 : n].mean(0), 1])
    return r - e @ unit(np.mean(directions, 0) @ fit(train, s))


def lexical(test, s, t, ids, i, j):
    vocab = {w: k for k, w in enumerate(s["terms"][ids])}
    poems = {k: p for _, k, p in test}
    echoes = []
    fresh = []
    seen = []
    last = []
    for k, n in zip(i, j):
        poem = poems[k]
        context = sum(poem[n - 16 : n], []) + poem[n][:2]
        previous = set(context)
        hits = np.zeros(len(ids))
        vectors = []
        for offset in H:
            line = poem[n + offset]
            for w in set(line) & vocab.keys():
                hits[vocab[w]] += 1 / len(H)
            vectors.append(
                unit(t["e"][t["enc"]([w for w in line if w not in previous])].sum(0))
            )
        fresh.append(np.mean(vectors, axis=0))
        echoes.append(hits)
        seen.append([w in previous for w in vocab])
        last.append([w in poem[n][:2] for w in vocab])
    return tuple(map(np.array, (echoes, fresh, seen, last)))


def controls(test, s, t, ids, i, j):
    rng = np.random.default_rng(114)
    poems = {k: p for _, k, p in test}
    groups = {k: g for g, k, p in test}
    same = []
    unrelated = []
    for k, n in zip(i, j):
        prev = set(sum(poems[k][n - 16 : n], []) + poems[k][n][:2])
        other = rng.choice(
            [h for h in poems if groups[h] != groups[k] and len(poems[h]) >= 33]
        )
        for dst, h in [(same, k), (unrelated, other)]:
            idx = [
                idx
                for idx in range(len(poems[h]))
                if h != k or not (-16 <= idx - n <= 0 or idx - n in H)
            ]
            vectors = []
            for at in rng.choice(idx, len(H), replace=False):
                v = [w for w in poems[h][at] if w not in prev]
                vectors.append(unit(t["e"][t["enc"](v)].sum(0)))
            dst.append(np.mean(vectors, axis=0))
    return np.array(same), np.array(unrelated)


def measures(q, p, y, judge, contrast):
    chosen = np.arange(len(y)), y
    return dict(
        gain=(((q - p) @ judge) * contrast).sum(1),
        bits=np.log2(q[chosen] / p[chosen]),
        top1=(q.argmax(1) == y).astype(float) - (p.argmax(1) == y),
        kl=(q * np.log((q / p).clip(1e-300))).sum(1),
    )


def passive(train, s, e, topic):
    centers = np.array(
        [
            unit(x[n - 4 : n].mean(0))
            for _, _, poem in train
            for x in [lines(poem, s)]
            for n in range(16, len(x))
        ]
    )
    return topic - e @ unit(centers.mean(0))


def profile(test, s, e, i, j, mode):
    table = {k: lines(poem, s) for _, k, poem in test}
    out = []
    for k, n in zip(i, j):
        past = table[k][n - 16 : n]
        if mode == "recency":
            weights = 2.0 ** (-np.arange(15, -1, -1) / 2)
        elif mode == "contrast":
            weights = np.r_[-np.ones(12) / 12, np.ones(4) / 4]
        elif mode == "persistent":
            weights = np.ones(16)
        out.append(unit(weights @ past))
    return np.array(out) @ e.T


def moby():
    import re
    from corpus import SOURCE, words

    text = SOURCE.with_name("moby_dick_pg2701.txt").read_text().split("\nEpilogue\n")[0]
    sections = re.split(r"(?m)^CHAPTER \d+\..*$", text)[1:]
    assert len(sections) == 135
    return [
        (i, i, [words(line) for line in chapter.splitlines() if words(line)])
        for i, chapter in enumerate(sections, 1)
    ]
