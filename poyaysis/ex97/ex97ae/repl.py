#!/usr/bin/env python3
"""Replay saved paired runs without recompiling Whitman."""

import json
from pathlib import Path

data = json.loads(Path(__file__).with_name("results.json").read_text())
print("Enter 1–24 for a paired poem, /scores, or /exit.")
while True:
    try:
        cmd = input("> ").strip()
    except EOFError:
        break
    if cmd == "/exit":
        break
    if cmd == "/scores":
        for name, bits in data["held_bits"].items():
            print(
                f"+ {name:10} {bits:.5f} bits/token   {data['copy_mass'][name]:.2%} copy"
            )
    elif cmd.isdigit() and 1 <= int(cmd) <= len(data["samples"]):
        sample = data["samples"][int(cmd) - 1]
        print("+", sample["prompt"], sample["seed"])
        for name, poem in sample["draws"].items():
            print("+", name)
            print(poem)
    else:
        print("+ Use /scores, 1–24, or /exit.")
