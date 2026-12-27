#!/usr/bin/env python3
"""Inspect saved comparisons without loading the checkpoint."""
import json
from pathlib import Path
import sys


def show(data, key):
    if key in data["heads"]:
        row = data["heads"][key]
        print("cue   previous     current      direct write")
        for char, groups in row["examples"].items():
            print(char, "   ", "   ".join(groups.values()))
        print("Source-neighborhood overlap with write neighbors", row["neighborhoods"])
        return
    if key != "/scores":
        print("/scores | L0H0 | L0H1 | L1H0 | L1H1 | /exit")
        return
    print("replacement   top 1    boundary    TV     cue error same / next")
    for name, row in data["scores"].items():
        a, b = row["cue_mae"]
        print(
            f"{name:12} {row['agreement']:7.2%} {row['boundary']:9.2%} {row['tv']:8.5f}   {a:.5f} / {b:.5f}"
        )


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    if sys.stdin.isatty():
        show(data, "/help")
    while True:
        try:
            command = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if command == "/exit":
            break
        show(data, command)
