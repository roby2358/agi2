#!/usr/bin/env python3
"""Saved ex91 comparisons."""
import json
from pathlib import Path

HELP = "/scores  /balanced  /heads  /quit"
NAMES = ["affine", "rank 85", "mixed ReLU", "nearest", "weighted", "separate"]


def show(data, heads):
    print("+ Positions", data["counts"])
    if heads:
        print(
            "+ Relative error in value writes, with teacher attention. Each pair shows heads 0 and 1."
        )
        print("+ Method            Pass 1          Pass 2")
    else:
        print(
            "+ Method          All    Miss    Both    Miss TV    Write errors 1/2    Miss gain [95% interval] in points"
        )
    for k, label in zip((*"ABCDEF", "C-linear"), [*NAMES, "no ReLU"]):
        row = data["arms"][k]
        errors = row["errors"]
        if heads:
            print(
                f"+ {k} {label:12}",
                *(f"{e['heads'][0]:.4f} {e['heads'][1]:.4f} " for e in errors),
            )
        else:
            top = " ".join(f"{row[z]['top']:7.2%}" for z in ("all", "miss", "both"))
            gain, lo, hi = row["gain"]
            print(
                f"+ {k} {label:10} {top} {row['miss']['tv']:9.4f}     {errors[0]['joint']:.4f} {errors[1]['joint']:.4f}    {100*gain:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"
            )


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line in ("/scores", "/balanced", "/heads"):
            show(data["balanced" if line == "/balanced" else "poems"], line == "/heads")
        else:
            print("+", HELP)
