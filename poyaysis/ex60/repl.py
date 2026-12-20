#!/usr/bin/env python3
"""Explore the ex60 block and compare saved CPU readouts."""

import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    python = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

from block import HERE, generate, load, trace

from ex59.decoding import DEFAULT, change

HELP = """Enter a prompt to generate 24 tokens with D.
/penalty N        Repetition penalty (default 4, 1 disables)
/compare PROMPT   Generate with A, B, C60, C61, C62 and D
/trace PROMPT     Inspect D's raw next token and strongest FFN contributions
/source N         Show a discovered direction's passage (numbered from 1)
/gain N PROMPT    Generate with D at 0–128× and its original decoder
/sweep            Show validation accuracy by FFN strength
/scores           Compare held-out top-1 and top-5 accuracy
/quit             Exit"""


def show(text):
    for line in text.splitlines():
        print("+", line)


def chat():
    penalty = DEFAULT
    model = load()
    data = json.loads((HERE / "results.json").read_text())
    sources = data["discovery"]["sources"]
    show("ex60 · D uses the discovered FFN. Enter a prompt or /help.")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if not line:
            continue
        if not sys.stdin.isatty():
            print(">", line)
        cmd, _, arg = line.partition(" ")
        if cmd == "/quit":
            break
        if cmd == "/penalty":
            penalty = change(line, penalty)
        elif cmd == "/scores":
            ev = data["evaluation"]
            show("Model    Top 1     Top 5")
            for n, (one, five) in ev["correct"].items():
                show(
                    f"{n:5}  {one / ev['positions']:8.3%}  {five / ev['positions']:8.3%}"
                )
        elif cmd == "/gain":
            value, _, prompt = arg.partition(" ")
            try:
                gain = float(value)
                if not 0 <= gain <= 128 or not prompt.strip():
                    raise ValueError
            except ValueError:
                show("Use /gain N PROMPT with N from 0 to 128.")
                continue
            show(generate(model, "D", prompt, gain=gain, penalty=penalty))
        elif cmd == "/sweep":
            val = json.loads((HERE / "sweep.json").read_text())["validation"]
            show(
                "Top 1 on 100 validation stories · D with original and refitted decoder"
            )
            for g in (1, 2, 4, 8, 16, 32, 64, 128):
                fixed = val["correct"][f"fixed_{g}"][0] / val["positions"]
                refit = val["correct"][f"D_{g}"][0] / val["positions"]
                show(f"{g:3}×   {fixed:8.3%}  {refit:8.3%}")
        elif cmd == "/compare" and arg:
            for n in model[-1]:
                show(f"{n}  {generate(model, n, arg, penalty=penalty)}")
        elif cmd == "/trace" and arg:
            t = trace(model, arg)
            show(
                f"Next token {t['next_text']!r} · {len(t['units'])} active units · score {t['score']:.6f}"
            )
            show("Head scalars  " + " ".join(f"{a:.3f}" for a in t["heads"]))
            show(
                f"Residual score {t['residual_score']:.6f} · FFN contribution {t['score'] - t['residual_score']:+.6f}"
            )
            for r in t["units"][:3]:
                j = r["direction"]
                show(f"/source {j + 1}  {r['effect']:+.6f}  {sources[j]['text']!r}")
        elif cmd == "/source":
            try:
                i = int(arg)
            except ValueError:
                i = 0
            if 1 <= i <= len(sources):
                m = sources[i - 1]
                show(
                    f"Row {m['row']}, token {m['offset']} · rank {m['rank']} · error {m['error']:.4f} · {m['stories']} supporting stories"
                )
                show(repr(m["text"]))
            else:
                show(f"Choose 1 through {len(sources)}.")
        elif cmd.startswith("/"):
            show(HELP)
        else:
            show(generate(model, "D", line, penalty=penalty))


if __name__ == "__main__":
    chat()
