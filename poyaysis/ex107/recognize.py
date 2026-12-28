"""Frozen continuation ranking on held-out stories."""

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "ex106"
sys.path.extend([str(SOURCE / "ex106b"), str(SOURCE)])
from heads import BANDS
from semantic import STOP, incidence

LABELS = ["real", "random", "matched", "shuffle", "later"]


ARTIFACT = ROOT / "transforms.npz"


def operators(weights):
    blocks = np.split(weights, 2 * len(BANDS), axis=1)
    return np.stack(
        [q @ k.T / np.sqrt(q.shape[1]) for q, k in zip(blocks[::2], blocks[1::2])]
    )


def build():
    path = SOURCE / "ex106b/heads.npz"
    if not path.exists():
        sys.exit("Run just cc-run in ../ex106/ex106b first.")
    with np.load(path) as source:
        np.testing.assert_array_equal(source["bands"], BANDS)
        np.savez(
            ARTIFACT,
            terms=source["terms"],
            bands=BANDS,
            E=source["e256"],
            T=operators(source["w256"]),
        )


def model():
    if not ARTIFACT.exists():
        build()
    with np.load(ARTIFACT) as data:
        np.testing.assert_array_equal(data["bands"], BANDS)
        return data["terms"].tolist(), data["E"], data["T"]


def cases(rows, terms):
    rng = np.random.default_rng(1064)
    chunks = np.array(
        [r[len(r) // 2 - 24 : len(r) // 2 + 36] for r in rows if len(r) >= 72]
    )
    call, real, later = chunks[:, :24], chunks[:, 24:36], chunks[:, 48:]
    ids = np.array([i if i and t not in STOP else -1 for i, t in enumerate(terms)])
    overlap = (
        incidence(call, ids, len(ids)) @ incidence(real, ids, len(ids)).T
    ).tocsr()
    selected = []
    for i, n in enumerate(overlap.diagonal()):
        if n == 0:
            continue
        row = overlap.getrow(i)
        choices = row.indices[(row.data == n) & (row.indices != i)]
        if len(choices):
            j = rng.choice(choices)
            k = (i + rng.integers(1, len(real))) % len(real)
            selected.append((i, j, k))
    a, b, c = np.array(selected).T
    answers = np.stack(
        [real[a], real[c], real[b], rng.permuted(real[a], axis=1), later[a]], axis=1
    )
    return call[a], answers, len(call)


def join(head, x, y, band):
    # x and y have one row per comparison.
    z = np.hstack([x, y])
    cut = x.shape[1]
    values = []
    for lag in range(band[0], min(band[1] + 1, z.shape[1])):
        i = np.arange(max(0, cut - lag), min(cut, z.shape[1] - lag))
        values.append(head[z[:, i], z[:, i + lag]].mean(1))
    return np.mean(values, axis=0)


def cosine(transformed, x, y, pool):
    def unit(rows):
        v = pool(transformed[rows], axis=1)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(norm == 0, 1, norm)

    return (unit(x) * unit(y)).sum(1)


def measure(embedding, transforms, calls, answers, terms):
    count = answers.shape[1]
    x = np.repeat(calls, count, axis=0)
    y = answers.reshape(len(x), -1)

    def content(row):
        return {i for i in row if i and terms[i] not in STOP}

    out = {
        "overlap": np.array([len(content(a) & content(b)) for a, b in zip(x, y)]),
    }
    for i, (t, band) in enumerate(zip(transforms, BANDS, strict=True), 1):
        transformed = embedding @ t
        h = transformed @ embedding.T
        if i == 1:
            out["fluency"] = h[y[:, :-1], y[:, 1:]].mean(1)
        out[f"join{i}"] = join(h, x, y, band)
        for pool in (np.max, np.mean):
            out[f"{pool.__name__}{i}"] = np.concatenate(
                [
                    cosine(transformed, x[j : j + 128], y[j : j + 128], pool)
                    for j in range(0, len(x), 128)
                ]
            )
    out["join_all"] = np.mean([out[f"join{i}"] for i in range(1, 5)], axis=0)
    return {k: v.reshape(-1, count) for k, v in out.items()}


def summary(v):
    d = v[:, 0, None] - v[:, 1:]
    tie = np.abs(d) <= 1e-10
    points = (d > 1e-10) + 0.5 * tie
    return dict(
        rate=points.mean(0).tolist(),
        ties=tie.sum(0).tolist(),
        se=(points.std(0) / np.sqrt(len(v))).tolist(),
    )


def main():
    from run import load

    vocab, rows = load()
    build()
    terms, embedding, transforms = model()
    assert terms == ["<unk>", *vocab]
    x, y, n = cases(rows[90000:], terms)
    values = measure(embedding, transforms, x, y, terms)
    report = {k: summary(v) for k, v in values.items()}
    print(n, len(x))
    for key, s in report.items():
        print(key, np.round(s["rate"], 4))

    def show(row):
        return " ".join(terms[i] for i in row)

    examples = [
        dict(
            call=show(x[i]),
            answers=list(map(show, y[i])),
            scores={k: v[i].tolist() for k, v in values.items()},
        )
        for i in range(5)
    ]
    result = dict(
        pooling="E @ T before vocabulary projection",
        bands=BANDS,
        eligible=n,
        calls=len(x),
        controls=LABELS[1:],
        metrics=report,
        examples=examples,
    )
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
