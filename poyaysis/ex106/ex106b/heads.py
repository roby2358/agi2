"""Compile four ordered attention targets into one shared word space."""

from pathlib import Path
import json
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax

ROOT = Path(__file__).parent
DISJOINT = ((1, 1), (2, 2), (3, 8), (9, 64))
BANDS = ((1, 1), (1, 5), (6, 16), (1, 64))
WIDTHS = (64, 128, 256)
D = 64


def flatten(rows):
    lengths = np.array(list(map(len, rows)))
    ends = np.repeat(lengths.cumsum(), lengths)
    remaining = np.minimum(ends - np.arange(1, len(ends) + 1), 64).astype(np.uint8)
    return np.concatenate(rows), remaining


def histogram(flat, size, d):
    tokens, remaining = flat
    out = np.zeros(size * size, np.int64)
    for start in range(0, len(tokens), 3000000):
        part = slice(start, start + 3000000)
        i = np.flatnonzero(remaining[part] >= d) + start
        keys = tokens[i].astype(np.int32) * size + tokens[i + d]
        out += np.bincount(keys, minlength=size * size)
    return out.reshape(size, size)


def band_counts(flat, size, bands):
    """Compute each lag once. Yield bands as soon as their last lag is counted."""
    active = {}
    totals = []
    for lag in range(1, max(hi for _, hi in bands) + 1):
        c = histogram(flat, size, lag)
        totals.append(int(c.sum()))
        freq = c / totals[-1]
        for band in bands:
            lo, hi = band
            if lo == lag:
                active[band] = np.zeros_like(freq)
            if lo <= lag <= hi:
                active[band] += freq
            if hi == lag:
                events = totals[lo - 1 : hi]
                yield band, active.pop(band) * np.mean(events), events


def target(c):
    expected = np.outer(c.sum(1), c.sum(0)) / c.sum()
    s = np.log((c / expected.clip(1e-12)).clip(1)) * c / (c + 5) / 0.35
    return softmax(s, axis=1)


def factor(a, d):
    s = np.log(a)
    s -= s.mean(1, keepdims=True)
    vals, u = eigh(s @ s.T, subset_by_index=(len(s) - d, len(s) - 1))
    root = vals**0.25
    return u * root * d**0.25, (s.T @ u) / root * d**0.25


def shared(m, width):
    _, w = eigh(m.T @ m, subset_by_index=(m.shape[1] - width, m.shape[1] - 1))
    return m @ w, w.T


def scores(e, w):
    blocks = np.split(e @ w, 8, axis=1)
    return [q @ k.T / np.sqrt(q.shape[1]) for q, k in zip(blocks[::2], blocks[1::2])]


def test_pairs(flat, band, rng):
    tokens, remaining = flat
    pairs = []
    for d in range(band[0], band[1] + 1):
        ix = rng.choice(
            np.flatnonzero(remaining >= d),
            100000 // (band[1] - band[0] + 1),
            replace=False,
        )
        a, b = tokens[ix], tokens[ix + d]
        ok = (a != 0) & (b != 0) & (a != b)
        pairs.append(np.stack((a[ok], b[ok])))
    return np.hstack(pairs)


def directions(s, banks):
    rates = []
    for a, b in banks:
        diff = s[a, b] - s[b, a]
        rates.append(float(((diff > 1e-10) + 0.5 * (np.abs(diff) <= 1e-10)).mean()))
    return rates


def semantic_tests(data, terms):
    from semantic import STOP, incidence, counts, trials, unseen_trials, affinity

    keep = np.array([i for i, w in enumerate(terms) if i and w not in STOP])
    lookup = np.full(len(terms), -1)
    lookup[keep] = np.arange(len(keep))
    c = counts(incidence(data[:90000], lookup, len(keep)))
    test = incidence(data[90000:], lookup, len(keep))
    bank = trials(test, c.diagonal())
    novel = unseen_trials(test, c)
    test_counts = counts(incidence(data[90000:], np.arange(len(terms)), len(terms)))
    return keep[bank], keep[novel], affinity(test_counts, 10000)


def semantic(score, tests):
    out = []
    for a, b, c, d in (t.T for t in tests[:2]):
        diff = (score[a, c] - score[a, d]) + (score[b, c] - score[b, d])
        out.append(float(((diff > 1e-10) + 0.5 * (np.abs(diff) <= 1e-10)).mean()))
    return out


def transform(head, tokens, pool):
    """Pool across token positions, then normalize the vocabulary vector."""
    pooled = pool(softmax(head[tokens], axis=1), axis=0)
    return pooled / np.linalg.norm(pooled)


def correspondence(heads, call, answer, pool):
    return [
        float(transform(head, call, pool) @ transform(head, answer, pool))
        for head in heads
    ]


def generate(heads, prompt, length, seed):
    return sample(heads, prompt, length, seed, BANDS)


def sample(heads, prompt, length, seed, bands):
    rng = np.random.default_rng(seed)
    past = list(prompt)
    for _ in range(length):
        votes = [
            s[past[max(0, len(past) - hi) : len(past) - lo + 1]].mean(0)
            for s, (lo, hi) in zip(heads, bands)
            if len(past) >= lo
        ]
        x = np.mean(votes, axis=0)
        x[0] = -np.inf
        x[past] = -np.inf
        top = np.argsort(-x, kind="stable")[:16]
        past.append(int(rng.choice(top, p=softmax(x[top]))))
    return past[len(prompt) :]


def streams(heads, tests, terms, bands):
    bank, _, aff = tests
    prompts = bank[:300, :2]
    y = np.array([sample(heads, p, 12, i, bands) for i, p in enumerate(prompts)])
    hit = aff[prompts[:, :, None], y[:, None, :]]
    wrong = aff[np.roll(prompts, 1, axis=0)[:, :, None], y[:, None, :]]
    delta = (hit - wrong).mean(1)
    ids = {w: i for i, w in enumerate(terms)}
    examples = {}
    for text in (ROOT / "example.txt").read_text().splitlines():
        p = [ids[w] for w in text.split()]
        examples[text] = " ".join(terms[i] for i in sample(heads, p, 12, 106, bands))
    return dict(
        first=float(delta[:, :4].mean()),
        last=float(delta[:, -4:].mean()),
        examples=examples,
    )


def evaluate(s, a, banks, tests):
    pred = softmax(s, axis=1)
    return dict(
        direction=directions(s, banks),
        semantic=semantic(s, tests),
        tv=float(np.abs(pred - a).sum(1).mean() / 2),
        top1=float((pred.argmax(1) == a.argmax(1)).mean()),
    )


def main():
    from run import load

    vocab, data = load()
    terms = ["<unk>", *vocab]
    train = flatten(data[:90000])
    test = flatten(data[90000:])
    rng = np.random.default_rng(106)
    banks = [test_pairs(test, b, rng) for b in BANDS]
    bands = list(dict.fromkeys(DISJOINT + BANDS))
    factors = {}
    current = {}
    report = dict(
        bands=BANDS,
        control_bands=DISJOINT,
        pairs=[len(b[0]) for b in banks],
        events=[],
        widths={},
    )
    for band, counts, totals in band_counts(train, len(terms), bands):
        a = target(counts)
        factors[band] = factor(a, D)
        if band in BANDS:
            current[band] = a
            report["events"].append(totals)
        print(band, sum(totals), flush=True)
    del counts, train, test
    targets = [current[b] for b in BANDS]
    blocks = [x for b in BANDS for x in factors[b]]
    m = np.hstack(blocks)
    old = np.hstack([x for b in DISJOINT for x in factors[b]])
    tests = semantic_tests(data, terms)
    report["trials"] = [len(t) for t in tests[:2]]
    report["full"] = []
    report["independent"] = []
    for a, q, k in zip(targets, blocks[::2], blocks[1::2]):
        s = np.log(a)
        s -= s.mean(1, keepdims=True)
        report["full"].append(
            dict(direction=directions(s, banks), semantic=semantic(s, tests))
        )
        report["independent"].append(evaluate(q @ k.T / np.sqrt(D), a, banks, tests))
    model = dict(terms=terms, bands=BANDS)
    for width in WIDTHS:
        original = scores(*shared(old, width))
        controls = dict(
            disjoint=streams(original, tests, terms, DISJOINT),
            inference_only=streams(original, tests, terms, BANDS),
        )
        del original
        e, w = shared(m, width)
        model[f"e{width}"] = e
        model[f"w{width}"] = w
        h = scores(e, w)
        unit = e / np.linalg.norm(e, axis=1, keepdims=True).clip(1e-12)
        cos = unit @ unit.T
        row = dict(
            embedding=semantic(cos, tests),
            heads=[evaluate(s, a, banks, tests) for s, a in zip(h, targets)],
            controls=controls,
            single=streams(h[:1], tests, terms, BANDS),
            combined=streams(h, tests, terms, BANDS),
            neighbors={
                word: [terms[i] for i in np.argsort(-cos[vocab[word]])[1:9]]
                for word in ("ocean", "bird", "the", "cake", "fish")
            },
        )
        report["widths"][width] = row
        print(width, row["embedding"], row["combined"]["examples"], flush=True)
        del h
    np.savez(ROOT / "heads.npz", **model)
    (ROOT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
