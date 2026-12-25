#!/usr/bin/env python3
"""Read ex82's recorded experiments without the checkpoint."""
import json
from pathlib import Path
from statistics import mean

data = json.loads(Path(__file__).with_name("results.json").read_text())
help_text = "/scores  /pairs  /null  /quit"


def show(cmd):
    if cmd == "/scores":
        print(
            "+ Program       KiB    Routes   Nonzero   Top vs 7     TV     Top vs exact"
        )
        for name, r in data["models"].items():
            print(
                f"+ {name:12} {r['bits']/8192:5.2f}  {r['routes']['match']:7.2%}   {r['routes']['nonzero']:7.2%}    {r['seven']['top']:7.2%}   {r['seven']['tv']:.4f}   {r['exact']['top']:7.2%}"
            )
    elif cmd == "/null":
        print("+ Program     Match   Shuffled   Error   Shuffled")
        for name, r in data["models"].items():
            if "null" in r:
                print(
                    f"+ {name:12} {r['routes']['match']:6.2%}   {mean(n['match'] for n in r['null']):6.2%}    {r['routes']['error']:.3f}    {mean(n['error'] for n in r['null']):.3f}"
                )
    elif cmd == "/pairs":
        p = data["pairs"]
        print("+ Matrix      Cosine   Shuffled   Sign match   Shuffled")
        for name, x, y in zip(
            ("FF0 out", "FF0 in", "FF1 in", "FF1 out"), p["observed"], p["null_mean"]
        ):
            print(
                f"+ {name:9}   {x[0]:+.3f}    {y[0]:+.3f}      {x[2]:6.2%}      {y[2]:6.2%}"
            )
    else:
        print("+", help_text)


if __name__ == "__main__":
    print("+", help_text)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        show(line)
