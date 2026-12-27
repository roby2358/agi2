#!/usr/bin/env python3
"""Read the committed comparison without loading model weights."""
import json
from pathlib import Path
import sys


def main():
    report = json.loads(Path(__file__).with_name("results.json").read_text())
    rows = report["samples"]
    print("+ /scores, /list, 1–24 for paired samples, /exit")
    while True:
        if sys.stdin.isatty():
            print("> ", end="", flush=True)
        cmd = sys.stdin.readline()
        if not cmd or cmd.strip() == "/exit":
            return
        cmd = cmd.strip()
        if cmd == "/scores":
            print("+ Unconstrained held-out bits/token")
            for name, score in report["held_bits"].items():
                print(f"+ {name:<12} {score:.5f}")
            print("+ Fresh opening margin")
            for name, score in report["margins"].items():
                print(f"+ {name:<12} {score:+.5f}")
            print(f"+ Treatment wins {report['wins']}/{report['paired']}")
        elif cmd == "/list":
            for i, row in enumerate(rows, 1):
                print(f"+ {i:2d} {row['seed']} {row['prompt']}")
        elif cmd.isdecimal() and len(cmd) <= 2 and 1 <= int(cmd) <= len(rows):
            row = rows[int(cmd) - 1]
            for name, poem in row["draws"].items():
                print(f"+ {name} · seed {row['seed']} · margin {row['margins'][name]}")
                print(poem)
        else:
            print("+ Use /scores, /list, a sample number, or /exit")


if __name__ == "__main__":
    main()
