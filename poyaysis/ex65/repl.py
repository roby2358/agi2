#!/usr/bin/env python3
"""Explore adaptive span discovery without rebuilding the registry."""

import json
import sys
from pathlib import Path

runs = json.loads(Path(__file__).with_name("results.json").read_text())["runs"]


def report(line):
    intact = runs["intact"]
    if line == "/widths":
        yield "Width  Candidates  Recurring  Covered  Selected"
        for r in intact["widths"]:
            n = r["width"]
            yield f"{n:5} {r['candidates']:11} {r['repeated']:10} {r['covered']:8} {intact['longest'][n]:9}"
        yield f"No recurring width for {intact['longest'][0]} windows."
    elif line == "/scale":
        pilot = json.loads(Path(__file__).with_name("pilot.json").read_text())["runs"][
            "intact"
        ]
        yield "Width  Cross-story clusters (500 → 5000)   Window coverage (500 → 5000)"
        for a, b in zip(pilot["widths"], intact["widths"]):
            yield f"{a['width']:5}   {a['repeated']:4} → {b['repeated']:4}                          {a['covered'] / len(pilot['selected']):6.2%} → {b['covered'] / len(intact['selected']):6.2%}"
    elif line == "/thresholds":
        yield "Cosine   Recurring clusters at widths 1 through 5"
        for k in intact["widths"][0]["thresholds"]:
            yield f"{float(k):.2f}     " + " ".join(
                f"{r['thresholds'][k]:5}" for r in intact["widths"]
            )
    elif line == "/overlap":
        audit = json.loads(Path(__file__).with_name("audit.json").read_text())
        for n, row in enumerate(audit["widths"], 1):
            yield f"{n} · {row['different']} clusters with distinct passages, {row['no_common_span']} with a disjoint pair"
            example = row["example"]
            if example:
                yield f"Cosine {example['cosine']:.6f} · {example['shared']} shared spans"
                for text in example["texts"]:
                    yield repr(text)
    elif line == "/controls":
        for k, d in runs.items():
            yield (
                k + " · recurring clusters " + str([r["repeated"] for r in d["widths"]])
            )
    elif line in {f"/pair {i}" for i in range(1, 6)}:
        r = intact["widths"][int(line[-1]) - 1]
        yield f"Closest cross-story pair · cosine {r['best_cosine']:.6f}"
        for i, text in zip(r["best_pair"], r["best_text"]):
            yield f"Window {i} · {text!r}"
    else:
        yield "/widths · /scale · /overlap · /pair N (1–5) · /thresholds · /controls · /quit"


if __name__ == "__main__":
    print("+ ex65 · 5,000 stories · /help for span discovery results")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if not sys.stdin.isatty():
            print(">", line)
        if line == "/quit":
            break
        for msg in report(line):
            print("+", msg)
