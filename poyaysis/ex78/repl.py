#!/usr/bin/env python3
"""Explore saved complete-linkage cuts, one character at a time."""

import json
from pathlib import Path


def main():
    cuts = json.loads(Path(__file__).with_name("groups.json").read_text())
    k = "192"
    print("+ Enter Chinese characters, /groups N, /levels or /quit. Starting at 192.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line == "/levels":
            print("+", " ".join(cuts))
        elif line.startswith("/groups "):
            level = line.split()[-1]
            if level in cuts:
                k = level
                print("+", k, "groups")
            else:
                print("+ Try /levels")
        elif line.startswith("/"):
            print("+ Enter characters, /groups N, /levels or /quit.")
        else:
            for ch in line:
                match = next(((r, g) for r, g in cuts[k].items() if ch in g), None)
                if match:
                    r, g = match
                    print(f"+ {ch} → {r!r}  {g!r}")
                else:
                    print("+ Unknown", ch)


if __name__ == "__main__":
    main()
