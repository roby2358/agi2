#!/usr/bin/env python3
"""Inspect saved counterfactual contrasts without loading Daughter."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "results.json").read_text())
follow = json.loads((ROOT / "follow.json").read_text())
pairs = {r["chars"]: r for r in data["rows"]}


def show(command):
    if command == "/pairs":
        print(" ".join(pairs))
    elif command in ("/scores", "/disjoint"):
        subset = "all" if command == "/scores" else "disjoint"
        for name, (mean, lo, hi) in data["stats"][subset].items():
            print(f"{name:16} {mean:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    elif command == "/delay":
        print("Gap    Letters     After stop    Letters without output sound")
        for i, (a, b, c) in enumerate(
            zip(
                follow["letters"]["all"]["full"],
                follow["stop"]["all"]["full"],
                follow["letters"]["all"]["no_sound"],
            )
        ):
            print(f"{i:3}   {a[0]:+.4f}        {b[0]:+.4f}       {c[0]:+.4f}")
    elif command in pairs:
        row = pairs[command]
        print(command, *row["finals"], "· gaps 0, 1, 2")
        for name in ("full", "no_sound", "embedding"):
            print(f"{name:12}", *(f"{x:+.4f}" for x in row[name]))
    else:
        print("/scores /disjoint /delay /pairs or a pair such as 草木 · /exit")


if __name__ == "__main__":
    print(
        "Change in log odds · negative discourages a matching final, positive favors it."
    )
    if sys.stdin.isatty():
        show("/help")
    while True:
        try:
            command = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if command == "/exit":
            break
        show(command)
