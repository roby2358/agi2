"""Compile word relations from the indented Leaves of Grass edition."""

import hashlib
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np

MODEL = Path(__file__).with_name("weights.npz")
BANDS = ((1, 1), (1, 5), (6, 16), (1, 64))
RANK = 64


def words(text):
    return re.findall(
        "[a-z]+",
        re.sub("(?<=[a-z])['’](?=[a-z])", "", text.lower().replace("&", " and ")),
    )


def poems(text):
    row = []
    note = False
    for line in text.splitlines():
        label = line.strip()
        if note or label.startswith("["):
            note = "]" not in line
        elif label and not label.isdigit() and label != "Walt Whitman":
            if line[0].isspace():
                row.extend(words(line))
            elif row:
                yield row
                row = []
    if row:
        yield row


def split(path):
    rows = list(poems(path.read_text(encoding="utf8")))
    if len(rows) < 10:
        raise ValueError("Expected indented verse with unindented titles")
    random.Random(97).shuffle(rows)
    cut = round(len(rows) / 10)
    return rows[cut:], rows[:cut]


def encode(rows, terms):
    index = {w: i for i, w in enumerate(terms)}
    return [np.array([index.get(w, 0) for w in row], dtype=int) for row in rows]


def counts(rows, n, lag):
    pairs = np.concatenate([row[:-lag] * n + row[lag:] for row in rows])
    return np.bincount(pairs, minlength=n * n).reshape(n, n)


def embedding(rows, n):
    blocks = []
    for start, stop in BANDS:
        table = np.zeros((n, n))
        events = []
        for lag in range(start, stop + 1):
            c = counts(rows, n, lag)
            if c.sum():
                events.append(c.sum())
                table += c / events[-1]
        if not events:
            raise ValueError("Need longer poems for the lag bands")
        table *= np.mean(events)
        expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
        score = (
            np.log((table / expected.clip(1e-12)).clip(1)) * table / (table + 5) / 0.35
        )
        score -= score.mean(1, keepdims=True)
        eig, u = np.linalg.eigh(score @ score.T)
        left = u[:, -RANK:]
        root = eig[-RANK:].clip(1e-12) ** 0.25
        blocks.extend([left * root, (score.T @ left) / root])
    m = np.column_stack(blocks) * RANK**0.25
    _, axes = np.linalg.eigh(m.T @ m)
    projection = axes[:, -256:]
    return m @ projection, projection.T


def forecast(e, c, prior):
    """Project a smoothed conditional lift in frequency-weighted coordinates."""
    table = np.log1p(c / (32 * prior))
    table -= (table @ prior)[:, None]
    rows = c.sum(1) + 1
    x = np.sqrt(rows / rows.sum())[:, None]
    y = np.sqrt(prior)[:, None]
    left, r = np.linalg.qr(x * e)
    right, s = np.linalg.qr(y * e)
    core = (left * x).T @ table @ (right * y)
    u, d, vt = np.linalg.svd(core, full_matrices=False)
    root = np.sqrt(d[:RANK]) * RANK**0.25
    return np.linalg.solve(r, u[:, :RANK] * root), np.linalg.solve(
        s, vt[:RANK].T * root
    )


def successor_tables(rows, n):
    # Store counts, never a dense vocabulary cube or cross-poem transitions.
    pairs = counts(rows, n, 1)
    i, j = np.nonzero(pairs)
    triples = np.concatenate(
        [np.column_stack((row[:-2], row[1:-1], row[2:])) for row in rows]
    )
    keys, frequency = np.unique(
        triples[triples.all(axis=1)], axis=0, return_counts=True
    )
    return np.column_stack((i, j, pairs[i, j])), np.column_stack((keys, frequency))


def build(path):
    train, test = split(path)
    calibration, train = train[: len(test)], train[len(test) :]
    bank = compile_rows(
        train, calibration, hashlib.sha256(path.read_bytes()).hexdigest()
    )
    np.savez(MODEL, **bank)
    print(
        len(train),
        "construction poems,",
        len(test),
        "held out,",
        len(bank["terms"]) - 1,
        "words",
    )


def compile_rows(train, calibration, digest):
    from model import Model, allocations

    freq = Counter(w for row in train for w in row)
    terms = ["<unk>"] + [w for w, _ in freq.most_common(2048)]
    n = len(terms)
    if n < 257:
        raise ValueError("Need at least 256 distinct construction words")
    rows = encode(train, terms)
    freq = np.bincount(np.concatenate(rows), minlength=n) + 1
    p = freq / freq.sum()
    e, bands = embedding(rows, n)
    lag = [forecast(e, counts(rows, n, k), p) for k in range(1, 5)]
    pairs, triples = successor_tables(rows, n)
    bank = {
        "pairs": pairs,
        "triples": triples,
        "digest": digest,
        "terms": np.array(terms),
        "prior": p,
        "embedding": e,
        "bands": bands,
        "lag": np.array(lag),
        "weights": np.zeros(5),
    }
    bank["weights"] = allocations(Model(bank), encode(calibration, terms))
    print(len(calibration), "calibration poems, allocations", bank["weights"])
    return bank


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
