#!/usr/bin/env python3
"""Read cached escape probabilities and terminal outcomes."""
import json, sys
from pathlib import Path


def load(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


d = load("results")
samples = load("terminal")
texts = load("loops")
helptext = (
    "+ /end for terminal loops, /break for first escapes, /case 1 through 54, /quit"
)
print(helptext)
for line in sys.stdin:
    s = line.strip()
    if s == "/quit":
        break
    if s == "/end":
        print("+ Arm          Greedy loops    Sampled loops    Re-entered (sampled)")
        for name, row in samples.items():
            g, r = row["greedy"], row["sampled"]
            print(
                "+ %-12s %3d/%d        %4d/%d        %4d"
                % (
                    name,
                    g["terminal"],
                    g["n"],
                    r["terminal"],
                    r["n"],
                    r["terminal"] - r["unbroken"],
                )
            )
    elif s == "/break":
        print("+ First escape within 64 further characters")
        for name, row in d["arms"].items():
            print(
                "+ %-12s sampled %6.2f%%   greedy %6.2f%%"
                % (name, *[x * 100 for x in row["64"]])
            )
    elif s.startswith("/case ") and s[6:].isdigit() and 1 <= int(s[6:]) <= len(texts):
        i = int(s[6:]) - 1
        r = d["rows"][i]
        print("+", repr(texts[i]))
        print(
            "+ Threshold",
            r["end"],
            "cycle",
            repr(r["cycle"]),
            "extra repeats in characters before break",
            r["observed"],
            "terminal",
            r["terminal"],
        )
        for name, row in samples.items():
            print(
                "+ %-12s terminal in %2d/32 samples"
                % (name, row["sampled"]["by_case"][i])
            )
    else:
        print(helptext)
