#!/usr/bin/env python3
"""Inspect the saved order controls."""

import json
import sys
from pathlib import Path

data = json.loads(Path(__file__).with_name("results.json").read_text())
controls = data["controls"]


def report(cmd):
    if cmd == "/scores":
        yield "Run      Cross-story clusters   Windows in them   Median error"
        for r in [data["original"], *controls]:
            yield f"{r.get('seed', 'intact')!s:8} {r['repeated']:20} {r['repeated_windows']:17} {r['error_quartiles'][1]:14.4f}"
    elif cmd == "/matches":
        yield "Seed   Assigned cosines in intact rank order"
        for r in controls:
            yield str(r["seed"]) + "    " + " ".join(f"{v:.3f}" for v in r["cosine"])
    else:
        yield "/scores  compare recurrence and fit | /matches  compare heads | /quit  exit"


if __name__ == "__main__":
    print("+ Type /help for commands.")
    while True:
        try:
            cmd = input("> ").strip()
            if not sys.stdin.isatty():
                print(cmd)
        except EOFError:
            break
        if cmd == "/quit":
            break
        for line in report(cmd):
            print("+", line)
