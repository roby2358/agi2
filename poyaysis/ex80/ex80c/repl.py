#!/usr/bin/env python3
"""Inspect the recorded intervention measurements."""
import json
from pathlib import Path
import sys


def main():
    print("+ Daughter · /tang /daughter /switches /streaks /quit")
    while True:
        try:
            cmd = input("> " if sys.stdin.isatty() else "").strip().lstrip("/")
        except EOFError:
            break
        if cmd == "quit":
            break
        if not show_command(cmd):
            print("+ /tang /daughter /switches /streaks /quit")


def show_command(cmd):
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    if cmd in ("tang", "daughter"):
        print("+", cmd, "      n     changed    TV     bits saved")
        r = data[cmd]
        for name, row in (r["strata"] | r["paths"]).items():
            print(
                f"+ {name:16} {row['n']:5} {row['flip']:7.2%} {row['tv']:.3f} {row['bits_saved']:+.3f}"
            )
    elif cmd == "switches":
        for k in ("stay", "switch"):
            flip, tv = data[cmd][k]
            print(f"+ {k} changed {flip:.2%} TV {tv:.3f}")
    elif cmd == "streaks":
        for n, s in data[cmd].items():
            print(
                f"+ Run of {n}, probability of another {s['early']:.2%} → {s['full']:.2%}"
            )
    else:
        return False
    return True


if __name__ == "__main__":
    main()
