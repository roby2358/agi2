"""Shared Whitman measurements. Keep original line boundaries across OOV gaps."""

from functools import lru_cache
from collections import Counter, defaultdict
import sys
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ex97e"))
from bridge import Whitman, compile_maps, replace, split, segments, distribution
from residual import T

e = Whitman()
train, held = split()
codec = e.codec
labels = codec.labels
V = len(labels)
content = e.content


def lines(poem):
    return [
        [i for i in codec.segment(line) if i is not None and content[i]]
        for line in poem.splitlines()
    ]


def save(**data):
    text = json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.item())
    Path(sys.argv[0]).resolve().with_name("results.json").write_text(text + "\n")
    print(text[:700])


def incidence(rows):
    indices = [i for row in rows for i in set(row)]
    ends = np.cumsum([0] + [len(set(row)) for row in rows])
    return sparse.csr_matrix(
        (np.ones(len(indices)), indices, ends), shape=(len(rows), V)
    )


def blocks(width):
    for poem in train:
        rows = lines(poem)
        for j in range(0, len(rows), width):
            yield sum(rows[j : j + width], [])


def association(width):
    x = incidence(list(blocks(width)))
    joint = (x.T @ x).toarray()
    freq = joint.diagonal().copy()
    np.fill_diagonal(joint, 0)
    return joint, freq, len(freq), x.shape[0]


def pairs(poems):
    for p, poem in enumerate(poems):
        rows = lines(poem)
        for j in range(2, len(rows)):
            cue = sorted(set(rows[j - 2] + rows[j - 1]))
            fresh = sorted(set(rows[j]) - set(cue))
            if len(cue) >= 2 and fresh:
                yield p, cue, fresh


def matched(poems):
    # Rotate within poem, dropping any repeated cue words from controls too.
    by = {}
    for p, c, f in pairs(poems):
        by.setdefault(p, []).append((c, f))
    for rows in by.values():
        for j, (c, f) in enumerate(rows):
            other = sorted(set(rows[(j + len(rows) // 2) % len(rows)][1]) - set(c))
            if len(rows) < 4 or not other:
                continue
            yield c, f, other


def contrast(matrix, poems):
    values = []
    for c, f, other in matched(poems):
        a = matrix[np.ix_(c, f)].mean()
        b = matrix[np.ix_(c, other)].mean()
        values.append((a, b))
    a, b = np.array(values).T
    return dict(
        n=len(a),
        next_mean=a.mean(),
        remote_mean=b.mean(),
        win=(np.sign(a - b).mean() + 1) / 2,
    )


dev, confirm = held[: len(held) // 2], held[len(held) // 2 :]


def lift(width):
    joint, f, _, n = association(width)
    i, j = joint.nonzero()
    count = joint[i, j]
    joint[i, j] = np.maximum(0, np.log(n * count / (f[i] * f[j]))) * count / (count + 3)
    return joint.astype("f")


def groups(shuffle=False):
    # Abstract each word by its strongest signed descriptor component.
    x = e.desc
    g = np.abs(x).argmax(1)
    g = g * 2 + (x[np.arange(V), g] < 0)
    if shuffle:
        g[content] = np.random.default_rng(97).permutation(g[content])
    return sparse.csr_matrix((content.astype(float), (np.arange(V), g)), shape=(V, 48))


def normalize(x):
    return x / np.maximum(x.sum(1, keepdims=True), 1e-12)


@lru_cache(None)
def future():
    return replace(e.model, compile_maps(e, train)[0]["future"])


def base(ids):
    h = np.asarray(ids[-T:], int)[None, :]
    return distribution(h, future(), True, True)[0][0, 0].astype(float)


def cues(ids):
    return list(dict.fromkeys(i for i in ids if content[i]))


def steer(p, evidence, strength):
    # Each content candidate gets satisfaction in [exp(-strength),1].
    q = p.copy()
    q[content] *= np.exp(strength * (evidence[content] - 1))
    q[content] *= p[content].sum() / q[content].sum()
    return q


def solve(p, ids, a, strength=1):
    keys = cues(ids)
    if not keys:
        return p
    return steer(p, np.minimum(1, a[keys].mean(0)), strength)


def panel(poems):
    for k, poem in enumerate(poems):
        for seq in segments(codec, poem):
            for j in range(8, len(seq), 4):
                ids = [0] + seq[max(0, j - 24) : j]
                if len(cues(ids)) >= 2:
                    yield k, ids, seq[j]


def compare(poems, arms):
    rows = []
    for k, ids, t in panel(poems):
        p = base(ids)
        qs = [op(p, ids) for op in arms.values()]
        rows.append(
            [
                k,
                content[t] and t not in ids,
                -np.log2(p[t]),
                *[np.log2(q[t] / p[t]) for q in qs],
            ]
        )
    x = np.asarray(rows)

    def stats(y):
        return dict(
            n=len(y),
            poems=len(np.unique(y[:, 0])),
            baseline_bits=y[:, 2].mean(),
            gain_bits=dict(zip(arms, y[:, 3:].mean(0))),
        )

    return dict(all=stats(x), fresh=stats(x[x[:, 1] > 0]))


def recurrent(p, ids, a, rounds=3):
    keys = cues(ids)
    if not keys:
        return p
    evidence = a[keys]
    weights = np.full(len(keys), 1 / len(keys))
    for step in range(rounds):
        q = steer(p, np.minimum(1, weights @ evidence), 4)
        support = evidence @ q / q[content].sum()
        weights = softmax(4 * support)
    return q


OPENINGS = (
    "i see the sea",
    "i hear the birds",
    "the night and the stars",
    "the city and the streets",
    "the body and the soul",
    "the grass and the earth",
    "the ship and the waves",
    "the sun and the moon",
)


def generate(prompt, op, seed, length=48):
    ids = [0] + codec.encode(prompt)
    offset = len(ids)
    rng = np.random.default_rng(seed)
    for _ in range(length):
        p = op(base(ids), ids, ids[:offset])
        ids.append(int(np.argmax(np.log(np.maximum(p, 1e-100)) + rng.gumbel(size=V))))
    return ids[offset:]


def score_draw(ids, anchors, j):
    fresh = [i for i in ids[24:] if content[i] and i not in anchors[j]]
    margin = None
    if fresh:
        y = e.desc[fresh].mean(0)
        scores = np.array([e.desc[key].mean(0) @ y for key in anchors])
        margin = scores[j] - np.delete(scores, j).mean()
    triples = list(zip(ids, ids[1:], ids[2:]))
    return [
        np.nan if margin is None else margin,
        len(fresh),
        len(triples) - len(set(triples)),
    ]


def draws(arms, seeds=2, start=97000, paired=False):
    # Use the existing D descriptors as a separate readout of prompt specificity.
    margins = {}
    anchors = [cues(codec.encode(t)) for t in OPENINGS]
    out = {}
    for name, op in arms.items():
        samples, rows = [], []
        for j, text in enumerate(OPENINGS):
            for seed in range(seeds):
                ids = generate(text, op, start + seeds * j + seed)
                rows.append(score_draw(ids, anchors, j))
                samples.append(dict(prompt=text, suffix=codec.decode(ids), ids=ids))
        margins[name] = np.asarray(rows)[:, 0].reshape(len(OPENINGS), seeds)
        out[name] = dict(
            zip(("margin", "fresh_tokens", "duplicate_triples"), np.nanmean(rows, 0))
        )
        out[name]["scored"] = int(np.isfinite(np.asarray(rows)[:, 0]).sum())
        Path(sys.argv[0]).resolve().with_name(name + ".json").write_text(
            json.dumps(samples, indent=1) + "\n"
        )
    if paired:
        gap = margins["fuzzy"] - margins["future"]
        out["paired_margin"] = bootstrap(
            {
                j: [[x] for x in row if np.isfinite(x)]
                for j, row in enumerate(gap)
                if np.isfinite(row).any()
            }
        )
    return out


def anchored(p, ids, a, opening):
    anchor = cues(opening)
    if not anchor:
        return solve(p, ids[-24:], a, 4)
    local = cues(ids[-24:]) or anchor
    topical = np.minimum(1, a[anchor].mean(0))
    nearby = np.minimum(1, a[local].mean(0))
    return steer(p, (topical + nearby) / 2, 4)


@lru_cache(None)
def grammar():
    counts = defaultdict(Counter)
    for poem in train:
        for seq in segments(codec, poem):
            for j, t in enumerate(seq):
                for n in (1, 2):
                    if j >= n:
                        counts[tuple(seq[j - n : j])][t] += 1
    return counts


def phrase(p, h):
    for n in (1, 2):
        counts = grammar().get(tuple(h[-n:]))
        if not counts:
            continue
        total = sum(counts.values())
        weight = 0.8 * total / (total + len(counts) + 3)
        p = p * (1 - weight)
        p[list(counts)] += weight * np.array(list(counts.values())) / total
    return p


def combined(p, h, a, opening):
    return anchored(phrase(p, h), h, a, opening)


def bootstrap(rows):
    # Paired resampling by poem or prompt, ratios weighted by positions.
    sums = np.array([np.sum(group, axis=0) for group in rows.values()])
    n = np.array([len(group) for group in rows.values()])
    idx = np.random.default_rng(9716).integers(len(n), size=(4000, len(n)))
    boot = sums[idx].sum(1) / n[idx].sum(1)[:, None]
    return dict(
        groups=len(n),
        positions=n.sum(),
        mean=(sums.sum(0) / n.sum()).tolist(),
        limits=np.percentile(boot, [2.5, 97.5], axis=0).T.tolist(),
    )
