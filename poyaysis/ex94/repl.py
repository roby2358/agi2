#!/usr/bin/env python3
"""Read ex94 measurements without the simulator or checkpoint."""
import json
from pathlib import Path


def report(data, traffic):
    print("+ Positions", data["counts"])
    if traffic:
        print("+ Policy       Exact scores  Exact values  Exact value mass")
    else:
        print(
            "+ Policy         All    Miss    Both  Miss TV   Miss gain vs shipped [95%] in points"
        )
    for name, row in data["scores"].items():
        if traffic:
            t = row["traffic"]
            print(
                f"+ {name:11} {t['scores']:12.2%} {t['values']:13.2%} {t['mass']:17.2%}"
            )
        else:
            diff, lo, hi = [100 * x for x in row["gain"]]
            print(
                f"+ {name:11} {row['all']['top']:7.2%} {row['miss']['top']:7.2%} {row['both']['top']:7.2%} {row['miss']['tv']:8.4f}  {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            )
    if not traffic:
        diff, lo, hi = [100 * x for x in data["scores"]["error25"]["vs_frequency"]]
        print(
            f"+ error25 minus freq25 on misses {diff:+.2f} [{lo:+.2f}, {hi:+.2f}] points"
        )


def main():
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    usage = "/scores  /balanced  /reads  /reads balanced  /quit"
    print("+", usage)
    while True:
        try:
            cmd = input("> ").strip()
        except EOFError:
            return
        if cmd == "/quit":
            return
        if cmd not in ("/scores", "/balanced", "/reads", "/reads balanced"):
            print("+", usage)
            continue
        report(
            data["balanced" if cmd.endswith("balanced") else "poems"],
            cmd.startswith("/reads"),
        )


if __name__ == "__main__":
    main()
