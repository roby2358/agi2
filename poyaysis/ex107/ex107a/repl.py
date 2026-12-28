#!/usr/bin/env -S uv run --locked python
"""Score a call and two alternatives using saved construction statistics."""

import json
import sys
import numpy as np
from profiles import ROOT, features, model, scores


def main():
    profiles = json.loads((ROOT / "results.json").read_text())["profiles"]
    terms, e, t = model()
    ids = {w: i for i, w in enumerate(terms)}
    space = e @ t
    pool = "mean"
    print("+ Enter call | answer | alternative · /mean /max /profile /help /exit")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if line == "/exit":
            break
        if line in ("/mean", "/max"):
            pool = line[1:]
            print("+ Pool", pool)
            continue
        if line == "/profile":
            profile = profiles[pool]
            for key in ("real", "random"):
                print("+", key, "T1–T4", *np.round(profile[key]["center"], 4))
            print("+ Guard flags averages above", round(profile["ceiling"], 4))
            continue
        parts = [[ids.get(w, 0) for w in s.split()] for s in line.split("|")]
        if len(parts) != 3 or not all(parts):
            print(
                "+ Use 24 words | 12 words | 12 words. No punctuation. Copy repeats the call ending."
            )
            print(
                "+ Central and joint favor typical scores. Contrast compares real and random profiles. Higher wins within each row."
            )
            continue
        if list(map(len, parts)) != [24, 12, 12]:
            print("+ Outside calibration lengths (24 | 12 | 12).")
        if any(0 in p for p in parts):
            print("+ Unknown words mapped to <unk>.")
        x = np.array(parts[:1])

        def vector(answer):
            return features(space, x, np.array([[answer]]))[pool][0, 0]

        f = np.stack([vector(answer) for answer in parts[1:] + [parts[0][-12:]]])
        print("+", pool, "· higher wins within each row")
        print("+ Guarded uses T4 and subtracts 3 above the average cosine ceiling.")
        print("+ metric       answer alternative       copy")
        for name, v in list(zip(("T1", "T2", "T3", "T4"), f.T)) + list(
            scores(f, profiles[pool]).items()
        ):
            print(f"+ {name:10}", *(f"{value:10.4f}" for value in v))


if __name__ == "__main__":
    main()
