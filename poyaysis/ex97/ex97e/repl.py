#!/usr/bin/env -S uv run --locked python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from bridge import Whitman, compile_maps, split, replace, ROOT, json, sys

e = Whitman()
base = e.model
arms, _ = compile_maps(e, split()[0])
mode = "future"
seed = 9700
print("+ Enter a line or /mode D|future|shuffle|same|full, /seed N, /scores, /quit")
for line in sys.stdin:
    s = line.strip()
    if s == "/quit":
        break
    if s == "/scores":
        print("+ mode      lag4     lag12     bits    fresh")
        for name, row in json.loads((ROOT / "results.json").read_text())[
            "arms"
        ].items():
            print(
                "+ %-8s %.6f %.6f %7.3f %7.3f"
                % (name, *row["cue"][1:], row["all"]["bits"], row["fresh"]["bits"])
            )
    elif s.startswith("/mode ") and s[6:] in arms:
        mode = s[6:]
        print("+", mode)
    elif s.startswith("/seed ") and s[6:].isdecimal():
        seed = int(s[6:])
        print("+", seed)
    elif s.startswith("/"):
        print("+ /mode D|future|shuffle|same|full, /seed N, /scores, /quit")
    elif s:
        e.model = replace(base, arms[mode])
        try:
            print(e.write(s, "off", seed, 96)[0])
        except ValueError as err:
            print("+", err)
