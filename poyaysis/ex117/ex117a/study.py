"""Paired tests on next segments. Only the evaluator sees references."""

import json
from collections import defaultdict
from copy import copy
from itertools import islice
from pathlib import Path
import numpy as np
from bridge import joint, WINDOW
from dialogue import BUDGET, GAIN, SPAN, Chat, load, segments, render

ROOT = Path(__file__).parent


def lexical(row):
    return {w for w in row if w[0].isalnum()}


def f1(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def score(draft, prefix, ref, foil):
    out = lexical(draft.row)
    return dict(
        error=draft.error,
        length=len(draft.row),
        echo=f1(out, prefix),
        new8=f1(lexical(draft.row[:8]) - prefix, ref - prefix),
        first8=f1(lexical(draft.row[:8]), ref),
        next=f1(out, ref),
        new=f1(out - prefix, ref - prefix),
        contrast=f1(out, ref) - f1(out, foil),
    )


def paired(model, story, split, draws):
    context = story[:split]
    prefix = [w for row in context for w in row]
    turns = [model.observe(row) for row in context[-4:]]
    target = model.project(model.context(turns), np.arange(len(model.keys)))
    ref, foil = map(lexical, story[split : split + 2])
    metrics = {}
    for name, history, reader in [
        ("previous", [], model.bridge.prediction),
        ("feedback", prefix, model.stream.prediction),
    ]:
        best, _ = model.run(turns, target, draws, GAIN, 0.0, history, reader)
        metrics[name] = score(best, lexical(prefix), ref, foil)
    return metrics


def evaluate(model, cases):
    rng = np.random.default_rng(117)
    rows = [paired(model, s, i, rng.random((BUDGET, SPAN))) for s, i in cases]
    return dict(stories=len(rows), stats=summary(rows))


def full_windows(stream):
    for text in stream:
        story = segments(text)
        length = 0
        for i, row in enumerate(story[:-2], 1):
            length += len(row)
            if length >= WINDOW:
                yield story, i
                break


def summary(rows):
    stats = {}
    rng = np.random.default_rng(42)
    indices = rng.integers(len(rows), size=(2000, len(rows)))
    for name in rows[0]:
        stats[name] = {}
        for key in rows[0][name]:
            x = np.array([r[name][key] for r in rows])
            delta = np.array([r["feedback"][key] for r in rows]) - x
            lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            stats[name][key] = dict(
                mean=float(x.mean()),
                feedback_minus_mean=float(delta.mean()),
                interval=[float(lo), float(hi)],
            )
    return stats


def samples(model):
    chat = Chat(model)
    lines = [
        "# Recursive sample",
        "",
        "Fixed inputs from example.txt. Each reply enters the next turn.",
        "",
        "~~~text",
    ]
    for text in (ROOT / "example.txt").read_text().splitlines():
        if text == "/exit":
            break
        lines.append("> " + text)
        if text == "/reset":
            chat = Chat(model)
            continue
        best, _ = chat.reply(text)
        lines.append("+ " + render(best.row))
    (ROOT / "SAMPLES.md").write_text("\n".join(lines + ["~~~", ""]))


def supported(matrix, i, j):
    a, b = matrix.indptr[i : i + 2]
    return j in matrix.indices[a:b]


def swaps(model, cases, b):
    """Cross two observed continuations after the same local suffix."""
    waiting = {}
    results = defaultdict(list)
    rng = np.random.default_rng(117)
    perm = rng.permutation(len(model.index))
    for n, story in enumerate(cases):
        for row in story:
            for i in range(5, len(row)):
                history = row[i - 5 : i]
                suffix = tuple(history[-2:])
                word = row[i]
                if not word.isalpha() or not all(
                    w in model.index for w in row[i - 5 : i + 1]
                ):
                    continue
                if suffix not in model.banks or word not in model.banks[suffix][0]:
                    continue
                if suffix not in waiting:
                    waiting[suffix] = (n, history, word)
                    continue
                prev, other, foil = waiting[suffix]
                if n == prev or word == foil or history[-3] == other[-3]:
                    continue
                del waiting[suffix]
                x, y = model.index[word], model.index[foil]
                diff = b.prediction(history) - b.prediction(other)
                gap = diff @ (b.dest[x] - b.dest[y])
                shuffled = diff @ (b.dest[perm[x]] - b.dest[perm[y]])
                direct = 0.0
                for lag in range(2, 5):
                    m = b.matrices[lag]
                    a = model.index[history[-1 - lag]]
                    c = model.index[other[-1 - lag]]
                    direct += m[a, x] - m[a, y] - m[c, x] + m[c, y]
                results["direct"].append(direct)
                results["all"].append(gap)
                results["permuted"].append(shuffled)
                unseen = all(
                    not supported(b.matrices[2], model.index[h[-3]], j)
                    for h in (history, other)
                    for j in (x, y)
                )
                if unseen:
                    results["unseen_lag3"].append(gap)
                    results["permuted_unseen_lag3"].append(shuffled)
    return {
        key: dict(
            n=len(gaps),
            win=float(np.mean([0.5 if abs(v) < 1e-10 else v > 0 for v in gaps])),
        )
        for key, gaps in results.items()
    }


def main():
    model, stream = load(True)
    samples(model)
    cases = list(islice((rows for s in stream if len(rows := segments(s)) >= 5), 512))
    results = dict(
        pairs=len(model.keys),
        vocabulary=len(model.index) - 1,
        opening=evaluate(model, [(s, 3) for s in cases]),
        full_window=evaluate(model, islice(full_windows(stream), 512)),
    )
    # Keep the earlier, purely local pair test reproducible.
    b = copy(model.bridge)
    results["swaps"] = swaps(model, cases, b)
    _, control = joint(b.incidence, b.matrices, b.dest.shape[1], False)
    b.set_basis(control)
    results["without_compatibility"] = swaps(model, cases, b)
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for group in ("opening", "full_window"):
        for name, stats in results[group]["stats"].items():
            print(group, name, {k: round(v["mean"], 5) for k, v in stats.items()})


if __name__ == "__main__":
    main()
