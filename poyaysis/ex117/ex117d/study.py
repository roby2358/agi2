"""Paired evaluation of the two-head open-item circuit in ex117a's 6-step loop."""

import json
import os
from itertools import islice
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from open_heads import (
    BUDGET,
    SPAN,
    WINDOW,
    OpenHeadChat,
    load_model,
    render,
    segments,
)

ROOT = Path(__file__).resolve().parent
MODES = ("baseline", "open_head_ungated", "open_head_gated", "open_head_sharp")


def lexical(row):
    return {w for w in row if w[0].isalnum()}


def f1(a, b):
    return 2 * len(a & b) / max(1, len(a) + len(b))


def score(draft, prefix, ref, foil, gate):
    out = lexical(draft.row)
    return dict(
        error=draft.error,
        length=len(draft.row),
        gate=gate,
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
    for mode in MODES:
        best, _, gate = model.run_open_heads(turns, target, draws, prefix, mode=mode)
        metrics[mode] = score(best, lexical(prefix), ref, foil, gate)
    return metrics


def summary(rows):
    stats = {}
    rng = np.random.default_rng(42)
    indices = rng.integers(len(rows), size=(2000, len(rows)))
    for name in MODES:
        stats[name] = {}
        for key in rows[0][name]:
            x = np.array([r[name][key] for r in rows])
            delta = x - np.array([r["baseline"][key] for r in rows])
            lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            stats[name][key] = dict(
                mean=float(x.mean()),
                minus_baseline=float(delta.mean()),
                interval=[float(lo), float(hi)],
            )
    return stats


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


def samples(model):
    lines = [
        "# Recursive sample (two-head open-item circuit)",
        "",
        "Fixed inputs from example.txt. Each reply enters the next turn.",
        "Head 1's top-3 open items before each reply are shown in brackets.",
        "",
    ]
    for mode in MODES:
        chat = OpenHeadChat(model, mode=mode)
        lines.extend([f"## {mode}", "", "~~~text"])
        for text in (ROOT / "example.txt").read_text().splitlines():
            if text == "/exit":
                break
            lines.append("> " + text)
            if text == "/reset":
                chat = OpenHeadChat(model, mode=mode)
                continue
            best, _, gate = chat.reply(text)
            if mode != "baseline":
                top = ", ".join(f"{w}:{p:.2f}" for w, p in chat.top_open(3))
                lines.append(f"  [gate={gate:.2f} | open={top}]")
            lines.append("+ " + render(best.row))
        lines.extend(["~~~", ""])
    (ROOT / "SAMPLES.md").write_text("\n".join(lines))


def main():
    model, stream = load_model()
    samples(model)
    cases = list(islice((rows for s in stream if len(rows := segments(s)) >= 5), 512))
    opening_cases = [(s, 3) for s in cases]
    full_cases = list(islice(full_windows(stream), 512))

    results = dict(
        pairs=len(model.keys),
        vocabulary=len(model.index) - 1,
        opening=evaluate(model, opening_cases),
        full_window=evaluate(model, full_cases),
    )
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    print("=== Paired Generation ===")
    for group in ("opening", "full_window"):
        print(f"\n[{group}]")
        for name in MODES:
            st = results[group]["stats"][name]
            print(
                f"  {name:18s} next={st['next']['mean']:.4f} ({st['next']['minus_baseline']:+.4f} {st['next']['interval']}) "
                f"new={st['new']['mean']:.4f} ({st['new']['minus_baseline']:+.4f}) "
                f"first8={st['first8']['mean']:.4f} ({st['first8']['minus_baseline']:+.4f}) "
                f"echo={st['echo']['mean']:.4f} gate={st['gate']['mean']:.3f}"
            )


if __name__ == "__main__":
    main()
