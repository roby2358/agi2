#!/usr/bin/env python3
"""Inspect per-head scores on each bank."""

import json
from pathlib import Path
import sys

data = json.loads(Path(__file__).with_name("results.json").read_text())
print("+ Enter a budget (64 or 128), reference, /help or /exit")
for line in iter(lambda: sys.stdin.readline(), ""):
    cmd = line.strip()
    if cmd == "/exit":
        break
    options = data["budgets"].get(
        cmd, {"reference": data["reference"]} if cmd == "reference" else {}
    )
    if not options:
        print("+ 64 · 128 · reference · /exit")
        continue
    for name, row in options.items():
        print("+", name, "· direction at 1, 1–5, 6–16, 1–64 · story · unseen · TV")
        for band, h in zip(data["bands"], row["heads"]):
            print(
                "+",
                band,
                *[f"{v:.2%}" for v in h["direction"] + h["semantic"]],
                round(h["tv"], 4),
            )
