#!/usr/bin/env python3
"""Explore saved removal measurements without loading Daughter."""
import json
from pathlib import Path

data = json.loads(Path(__file__).with_name("results.json").read_text())
help_text = "/scores  /balanced  /depth  /samples  /quit"
print("+", help_text)
while True:
    try:
        cmd = input("> ").strip()
    except EOFError:
        break
    if cmd == "/quit":
        break
    if cmd in ("/scores", "/balanced"):
        corpus = "balanced" if cmd == "/balanced" else "poems"
        print("+", corpus, data[corpus]["counts"])
        print("+ Policy       All @2   All @16   Miss @16   Miss TV @16   RMS @16")
        for name, d in data[corpus]["arms"].items():
            row = d["16"]
            print(
                f"+ {name:10} {d['2']['all']['top']:8.2%} {row['all']['top']:9.2%} {row['miss']['top']:10.2%} {row['miss']['tv']:13.4f} {row['rms']:10.3f}"
            )
    elif cmd == "/depth":
        print("+ Poem agreement by pass")
        for name, d in data["poems"]["arms"].items():
            print(
                "+", name, " ".join(f"{n}={r['all']['top']:.2%}" for n, r in d.items())
            )
    elif cmd == "/samples":
        for name, d in data["diagnostics"].items():
            for n in ("2", "16", "32"):
                print(
                    f"+ {name} pass {n}, adjacent repeats {d[n]['repeat']:.2%}",
                    d[n]["sample"].replace("\n", " / "),
                )
    else:
        print("+", help_text)
