#!/usr/bin/env python3
"""Read the paired Whitman draws without recompiling."""
from pathlib import Path
import json
import sys


def main():
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    print("+ /scores, sample number 1–24, /exit")
    while True:
        try:
            cmd = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            return
        if cmd == "/exit":
            return
        if cmd == "/scores":
            for k, v in data["held_bits"].items():
                print(f"+ {k:<10} {v:.5f} bits/token  margin {data['margins'][k]:+.6f}")
        elif cmd.isdecimal() and 1 <= int(cmd) <= len(data["samples"]):
            row = data["samples"][int(cmd) - 1]
            print("+", row["prompt"], row["seed"])
            for k, text in row["draws"].items():
                print("+", k, row["margins"][k])
                print(text)
        else:
            print("+ /scores, sample number 1–24, /exit")


if __name__ == "__main__":
    main()
