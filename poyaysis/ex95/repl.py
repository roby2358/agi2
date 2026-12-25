#!/usr/bin/env python3
"""Explore saved policy comparisons without the checkpoint."""
import json
from pathlib import Path


def report(data, corpus, ties):
    print("+", corpus, data[corpus]["counts"])
    rows = data[corpus]["scores"]
    if ties:
        print(
            "+ Policy          Early   Late    Late minus early on misses [95%], points"
        )
    else:
        print(
            "+ Policy           KiB     All    Miss   Both    Miss TV   Miss gain vs full [95%], points"
        )
    for name, r in rows.items():
        if name.endswith("-late"):
            continue
        if ties:
            if name == "shipped":
                continue
            late = rows[name + "-late"]
            diff, lo, hi = [100 * x for x in late["vs_early"]]
            print(
                f"+ {name:14} {r['miss']['top']:6.2%} {late['miss']['top']:7.2%}  {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            )
        else:
            size = f"{data['bytes'][name]/1024:.1f}" if name in data["bytes"] else "—"
            gain = ""
            if "vs_full" in r:
                diff, lo, hi = [100 * x for x in r["vs_full"]]
                gain = f"{diff:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            print(
                f"+ {name:12} {size:7} {r['all']['top']:6.2%} {r['miss']['top']:6.2%} {r['both']['top']:6.2%}  {r['miss']['tv']:.4f}   {gain}"
            )


def recent(data):
    print("+ Constant priorities leave the choice entirely to position.")
    print("+ Corpus   Policy             All    Miss  Value mass")
    for corpus in ("poems", "balanced"):
        for policy in ("constant", "full", "full-late", "constant-late"):
            r = data[corpus]["scores"][policy]
            print(
                f"+ {corpus:8} {policy:15} {r['all']['top']:7.2%} {r['miss']['top']:7.2%} {r['mass']:9.2%}"
            )


def main():
    data = json.loads(Path(__file__).with_name("results.json").read_text())
    commands = {
        "/scores": ("poems", False),
        "/balanced": ("balanced", False),
        "/ties": ("poems", True),
        "/ties balanced": ("balanced", True),
    }
    usage = "  ".join([*commands, "/recent", "/quit"])
    print("+", usage)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            return
        if line == "/quit":
            return
        if line == "/recent":
            recent(data)
        elif line in commands:
            report(data, *commands[line])
        else:
            print("+", usage)


if __name__ == "__main__":
    main()
