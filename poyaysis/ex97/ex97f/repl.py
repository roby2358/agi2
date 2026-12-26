#!/usr/bin/env -S uv run --locked python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json
from refrain import ROOT, engine, generate, ARMS

e = engine()
mode = "retire"
seed = None
helptext = "+ /mode future|retire|off|block|all, /seed greedy|N, /scores, /quit or enter a line"
print(helptext)
for line in sys.stdin:
    s = line.strip()
    if s == "/quit":
        break
    if s == "/scores":
        print("+ terminal loops with max periods 8 and 32")
        for group, summary in json.loads((ROOT / "results.json").read_text()).items():
            print("+", group)
            for a, r in summary.items():
                print(
                    "+ %-8s %3d/%d  %3d/%d"
                    % (a, r["terminal"], r["n"], r["wide"], r["n"])
                )
    elif s.startswith("/mode ") and s[6:] in (*ARMS, "all"):
        mode = s[6:]
        print("+", mode)
    elif s.startswith("/seed ") and (s[6:] == "greedy" or s[6:].isdecimal()):
        seed = None if s[6:] == "greedy" else int(s[6:])
        print("+", s[6:])
    elif s.startswith("/"):
        print(helptext)
    elif s:
        try:
            for a, r in generate(
                e, e.prompt(s), seed, 128, ARMS if mode == "all" else [mode]
            ).items():
                print("+", a, "· continuation")
                print(r["sample"])
        except ValueError as err:
            print("+", err)
