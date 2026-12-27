#!/usr/bin/env python3
"""Read the saved results and examine paired samples without loading a model."""
import json
from pathlib import Path
import sys


def show(data, cmd):
    if cmd == "/scores":
        print(
            "Percent            Intact   Removed   Difference in points [95% interval]"
        )
        for name, r in data["stats"].items():
            lo, hi = r["interval"]
            print(
                f"{name:17} {r['intact']:7.2%} {r['removed']:8.2%}  {100*r['difference']:+6.2f}  [{100*lo:+.2f}, {100*hi:+.2f}]"
            )
        return
    if cmd.isdecimal() and 1 <= int(cmd) <= len(data["samples"]):
        a, b = data["samples"][int(cmd) - 1]
        first = next((i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        print("First disagreement (1-based)", first or "none")
        print("Intact\n" + a + "\nOutput sound removed\n" + b)
        return
    print("/scores | sample number 1–256 | /exit")


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    if sys.stdin.isatty():
        show(data, "/help")
    while True:
        try:
            cmd = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if cmd == "/exit":
            break
        show(data, cmd)
