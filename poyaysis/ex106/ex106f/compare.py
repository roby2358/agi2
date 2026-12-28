"""Compare four vocabularies of equal total width on the same head factors."""

import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from heads import (
    BANDS,
    D,
    band_counts,
    factor,
    flatten,
    target,
    test_pairs,
    semantic_tests,
    evaluate,
)
from semantic import incidence, counts, affinity
from run import load, top

ROOT = Path(__file__).resolve().parent
BUDGETS = (64, 128)


def axes(block, width):
    _, v = eigh(
        block.T @ block, subset_by_index=(block.shape[1] - width, block.shape[1] - 1)
    )
    return np.linalg.qr(block @ v[:, ::-1], mode="reduced")[0]


def predict(block, basis):
    projected = block if basis is None else basis @ (basis.T @ block)
    q, k = np.split(projected, 2, axis=1)
    return q @ k.T / np.sqrt(q.shape[1])


def summarize(rows):
    return dict(
        heads=rows,
        own=float(np.mean([r["direction"][i] for i, r in enumerate(rows)])),
        tv=float(np.mean([r["tv"] for r in rows])),
        semantic=np.mean([r["semantic"] for r in rows], axis=0).tolist(),
    )


def main():
    vocab, data = load()
    terms = ["<unk>", *vocab]
    n = len(terms)
    test = flatten(data[90000:])
    rng = np.random.default_rng(106)
    banks = [test_pairs(test, b, rng) for b in BANDS]
    tests = semantic_tests(data, terms)
    story = affinity(counts(incidence(data[:90000], np.arange(n), n)), 90000) / 0.35
    story -= story.mean(1, keepdims=True)
    story_axes, _ = top(story @ story.T, max(BUDGETS))
    targets = {}
    blocks = []
    for band, c, _ in band_counts(flatten(data[:90000]), n, BANDS):
        a = target(c)
        targets[band] = a
        blocks.append(np.hstack(factor(a, D)))
        print(band, flush=True)
    assert tuple(targets) == BANDS
    individual = [axes(b, max(BUDGETS) // 4) for b in blocks]
    immediate = axes(blocks[0], max(BUDGETS))
    joint = axes(np.hstack(blocks), max(BUDGETS))

    def measure(bases):
        return summarize(
            [
                evaluate(predict(block, u), a, banks, tests)
                for block, u, a in zip(blocks, bases, targets.values(), strict=True)
            ]
        )

    report = dict(
        bands=BANDS,
        words=n,
        pairs=[len(x[0]) for x in banks],
        trials=[len(x) for x in tests[:2]],
        reference=measure([None] * 4),
        budgets={},
    )
    for d in BUDGETS:
        options = {
            "independent": [u[:, : d // 4] for u in individual],
            "story": [story_axes[:, :d]] * 4,
            "immediate": [immediate[:, :d]] * 4,
            "joint": [joint[:, :d]] * 4,
        }
        report["budgets"][d] = {}
        for name, bases in options.items():
            row = measure(bases)
            report["budgets"][d][name] = row
            print(d, name, row["own"], row["tv"], row["semantic"], flush=True)
    (ROOT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
