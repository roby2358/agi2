#!/usr/bin/env python3
"""Explore the cached value compression measurements."""
import json
from pathlib import Path

HELP = "/poems  /balanced  /neighbors  /quit"


def interval(data):
    point, lo, hi = data
    return f"{100*point:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]"


def report(data):
    print("+ Positions", data["counts"])
    print(
        "+ Miss = two-character table fails. Both = removing second attention also fails."
    )
    print(
        "+ TV and relative write errors against exact values use misses. TV compares predictions with Daughter."
    )
    print("+ Program         Scalars    All    Miss    Both     TV   Err0   Err1")
    scores = data["scores"]
    for name, row in scores.items():
        m = row["miss"]
        top = " ".join(f"{row[k]['top']:7.2%}" for k in ("all", "miss", "both"))
        print(
            f"+ {name:16} {row['cost']:6} {top} {m['tv']:.4f} {m['error'][0]:.4f} {m['error'][1]:.4f}"
        )
    print(
        "+ Rank 8 vs shipped on misses, percentage points with paired 95% intervals",
        interval(scores["rank8"]["miss"]["gain"]),
    )
    print("+ Margin over 80% recovery", interval(scores["rank8"]["miss"]["margin"]))
    for name in ("shared-code", "shared-output"):
        print("+", name, "vs rank 8", interval(scores[name]["miss"]["vs_rank8"]))


def neighbors(data):
    print(
        "+ Nearest residual neighbor shares a manual category. Null shuffles categories within groups."
    )
    for name, heads in data.items():
        for i, row in enumerate(heads):
            lo, hi = row["interval"]
            print(
                f"+ {name:14} head {i} retained {row['preserved']:.2%} · category {row['match']:.2%} vs {row['null']:.2%} [{lo:.2%}, {hi:.2%}]",
                " ".join(row["examples"]).replace("\n", "↵"),
            )


if __name__ == "__main__":
    results = json.loads(Path(__file__).with_name("results.json").read_text())
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line == "/neighbors":
            neighbors(results["neighbors"])
        elif line in ("/poems", "/balanced"):
            report(results[line[1:]])
        else:
            print("+", HELP)
