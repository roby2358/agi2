#!/usr/bin/env python3
"""Inspect recorded pointer decisions without loading the model."""
import sys, json
from pathlib import Path

data = json.loads(Path(__file__).with_name("results.json").read_text())
helptext = "+ /scores, /song, /suppress FF0, /promote FF1, /quit"
print(helptext)
for line in sys.stdin:
    args = line.split()
    if args == ["/quit"]:
        break
    if args == ["/scores"]:
        print("+ arm          position    character    score energy")
        for name, r in data["arms"].items():
            print(
                "+ %-12s %8.3f%%   %8.3f%%   %8.3f%%"
                % (
                    name,
                    100 * r["position"],
                    100 * r["character"],
                    100 * r["explained"],
                )
            )
    elif args == ["/song"]:
        print("+ 你唱我也…   唱 total (copy)    聽 total (copy)")
        for name in ["intact", "24", "FF0", "replay", "FF1"]:
            r = data["song"][name]
            print(
                "+ %-10s %6.2f (%6.2f)   %6.2f (%6.2f)"
                % (name, *[100 * x for ch in "唱聽" for x in r[ch]])
            )
    elif (
        len(args) == 2
        and args[0] in ["/suppress", "/promote"]
        and args[1] in ["FF0", "FF1", "replay"]
    ):
        print("+ Winning position, bypass → intact (zero-based)")
        for e in data["arms"][args[1]][args[0][1:]]["examples"]:
            s = e["prefix"]
            a, b = e["bypass"], e["intact"]
            print("+", repr(s), a, repr(s[a]), "→", b, repr(s[b]))
    else:
        print(helptext)
