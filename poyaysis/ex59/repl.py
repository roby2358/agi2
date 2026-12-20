#!/usr/bin/env python3
"""Inspect the compiled heads without loading TinyStories."""

import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    python = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

from decoding import DEFAULT, change
from model import generate, load, select_build


def chat(out):
    data = json.loads((out / "results.json").read_text())
    heads = data["thresholds"]["0.9"]
    tok, x, u, w = load(out)
    print(
        f"+ {data['stories']:,} stories · {data['candidates']:,} candidates · 12 heads"
    )
    print("+ Enter a prompt for 24 greedy tokens. /help lists commands.")
    penalty = DEFAULT
    for_interactive = sys.stdin.isatty()
    while True:
        try:
            line = input("> " if for_interactive else "").strip()
        except EOFError:
            break
        if not line:
            continue
        if not for_interactive:
            print(">", line)
        if line == "/quit":
            break
        if line == "/help":
            print(
                "+ /heads lists support, /head N shows passages, /penalty N (4 by default, 1 disables), /quit exits."
            )
        elif line.split()[0] == "/penalty":
            penalty = change(line, penalty)
        elif line == "/heads":
            for i, rep in enumerate(heads["reps"]):
                print(
                    f"+ {i + 1:2}  F{rep:<4}  {heads['support'][i]} passages in {heads['story_counts'][i]} stories"
                )
        elif line.startswith("/head "):
            try:
                n = int(line.split(maxsplit=1)[1])
                if not 1 <= n <= 12:
                    raise ValueError
            except ValueError:
                print("+ Use /head 1 through /head 12.")
                continue
            for sample in data["examples"][str(heads["reps"][n - 1])]:
                print("+", repr(sample))
        elif line.startswith("/"):
            print("+ Try /help.")
        else:
            print(
                "+", generate(tok, x, u, w, line, penalty=penalty).replace("\n", "\n+ ")
            )


if __name__ == "__main__":
    _, out = select_build()
    chat(out)
