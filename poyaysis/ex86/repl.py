#!/usr/bin/env python3
"""Explore the fixed-budget comparison without rebuilding the model."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELP = "/poems  /balanced  /changes  /quit"


def show(data):
    print("+ Positions", data["counts"])
    print(
        "+ Miss means the pair table failed. Both also requires failure with second attention removed."
    )
    print("+ TV, relative first write error and paired gains use table misses.")
    print(
        "+ Program                  All    Miss    Both     TV  Error  Gain vs shipped [95% interval] in points"
    )
    for name, row in data["scores"].items():
        miss = row["miss"]
        top = " ".join(f"{row[key]['top']:7.2%}" for key in ("all", "miss", "both"))
        print(
            f"+ {name:21} {top} {miss['tv']:.4f} {miss['write_error']:.4f}",
            interval(miss.get("gain")),
        )
    print(
        "+ Downstream vs local",
        interval(data["scores"]["downstream"]["miss"]["vs_local"]),
    )


def interval(values):
    if not values:
        return ""
    gain, lo, hi = values
    return f"{gain*100:+6.2f} [{lo*100:+6.2f}, {hi*100:+6.2f}]"


def changes():
    masks = json.loads((ROOT / "masks.json").read_text())
    for key in ("local", "downstream"):
        pairs, values = [
            len(set(a) - set(b)) for a, b in zip(masks[key], masks["shipped"])
        ]
        print(
            f"+ {key} replaced {pairs}/2048 pair exceptions and {values}/32 value exceptions."
        )


if __name__ == "__main__":
    results = json.loads((ROOT / "results.json").read_text())
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line == "/changes":
            changes()
        elif line in ("/poems", "/balanced"):
            show(results[line[1:]])
        else:
            print("+", HELP)
