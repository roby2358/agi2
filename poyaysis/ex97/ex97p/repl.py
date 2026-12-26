#!/usr/bin/env -S uv run --locked python
"""Inspect one content vote or sample paired continuations on the same noise."""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
from soundings import base, codec, content, cues, generate, labels, lift, solve
import numpy as np

HELP = "Enter a prompt, /solve TEXT, /mode future|fuzzy, /seed N or /quit"


def inspect(text, a):
    h = [0] + codec.encode(text)
    keys = cues(h[-24:])
    p = base(h)
    q = solve(p, h[-24:], a, 4)
    print("+ Cues", [labels[i] for i in keys] or "none, abstaining")
    print("+   future    fuzzy  support  candidate")
    for i in np.argsort(-np.where(content, q, -1))[:8]:
        evidence = min(1, a[keys, i].mean()) if keys else 0
        print(f"+ {p[i]:8.3%} {q[i]:8.3%} {evidence:8.3f}  {labels[i]!r}")


def main():
    a = lift(12)
    modes = dict(
        future=lambda p, h, o: p, fuzzy=lambda p, h, o: solve(p, h[-24:], a, 4)
    )
    mode, seed = "fuzzy", 971000
    print("+", HELP)
    while True:
        try:
            s = input("> ").strip()
        except EOFError:
            break
        cmd, _, arg = s.partition(" ")
        if cmd == "/quit":
            break
        if cmd == "/mode" and arg in modes:
            mode = arg
            print("+", mode)
            continue
        if cmd == "/seed" and arg.isdecimal():
            seed = int(arg)
            print("+", seed)
            continue
        try:
            if cmd == "/solve" and arg:
                inspect(arg, a)
            elif not s or s.startswith("/"):
                print("+", HELP)
            else:
                ids = generate(s, modes[mode], seed)
                print(codec.decode(codec.encode(s) + ids))
        except ValueError:
            print("+ Use lower-case words in the D vocabulary. Try i see the sea.")


if __name__ == "__main__":
    main()
