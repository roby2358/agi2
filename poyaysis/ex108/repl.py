#!/usr/bin/env -S uv run --locked python
"""Try the four ex108 continuation rules."""

import json
import sys
from solver import ROOT, MODES, load_space, solve


def main():
    if not (ROOT / "results.json").exists():
        sys.exit("Run just cc-run first.")
    profiles = json.loads((ROOT / "results.json").read_text())["profiles"]
    terms, space, heads = load_space()
    ids = {w: i for i, w in enumerate(terms)}
    mode = "D"
    seed = 108
    print("+ Fuzzy solver D · Enter a prompt or /help")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not line:
            continue
        if line == "/exit":
            break
        parts = line.split()
        if (
            parts[0] == "/mode"
            and len(parts) == 2
            and parts[1].upper() in [*MODES, "ALL"]
        ):
            mode = parts[1].upper()
            print("+ Mode", mode)
            continue
        if parts[0] == "/seed" and len(parts) == 2 and parts[1].isdecimal():
            seed = int(parts[1])
            print("+ Seed", seed)
            continue
        if line.startswith("/"):
            print("+ /mode A|B|C|D|all · /seed N · /exit")
            print("+ A original · B direction · C adds topic · D adds exclusion")
            print("+ Use 24 words without punctuation. Each prompt generates 12 words.")
            continue
        call = [ids.get(w, 0) for w in parts[-24:]]
        if len(parts) != 24:
            print("+ Calibrated for 24 words. Using", len(call), "most recent words.")
        if 0 in call:
            print("+ Unknown words mapped to <unk>.")
        for key in MODES if mode == "ALL" else [mode]:
            y = solve(heads, space, profiles, call, seed, key)
            print("+", key, *[terms[i] for i in y])


if __name__ == "__main__":
    main()
