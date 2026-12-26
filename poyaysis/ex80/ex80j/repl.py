#!/usr/bin/env python3
"""Read the fitted-axis audit without loading the model."""
import json, sys
from pathlib import Path


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


data = read("results")
checks = read("partitions")
helptext = "+ /scores, /axis 1–24, /probe NAME, /quit\n+ " + ", ".join(checks)


def show(i):
    r = data["axes"][i]
    print(
        "+ axis %d   %d position changes   %d character changes"
        % (i + 1, r["position"], r["character"])
    )
    print(
        "+ Same source in %d character changes. Redistribution alone %d, copy mass alone %d."
        % (r["unchanged_source"], r["redistribute"], r["mass_only"])
    )
    b = r["boundary"]
    print(
        "+ After punctuation (%d prefixes), opener votes %d → %d, punctuation votes %d → %d"
        % (b["n"], *b["after"], *b["punctuation"])
    )
    print("+ query extremes", repr(r["query"]), "key extremes", repr(r["key"]))
    e = r["example"]
    if e:
        print("+", repr(e["text"]), repr(e["intact"]), "→", repr(e["cut"]))
    print("+ Cross-character effects in logits with absolute rank among 35 splits")
    print("+ contrast      predecessor    candidate")
    for name, c in checks.items():
        print(
            "+ %-12s" % name,
            *["%+.3f (%2d)" % (c["effect"][j][i], c["rank"][j][i]) for j in range(2)],
        )


def probe(name):
    c = checks[name]
    print("+", *data["groups"][name])
    for j, label in enumerate(["Predecessor", "Candidate"]):
        a = c["effect"][j]
        print("+ %s   intact %+.3f" % (label, a[-1]))
        for i in sorted(range(24), key=lambda i: -abs(a[i]))[:5]:
            print("+ axis %2d   %+.3f   rank %2d/35" % (i + 1, a[i], c["rank"][j][i]))


print(helptext)
for line in sys.stdin:
    cmd, _, arg = line.strip().partition(" ")
    if cmd == "/quit":
        break
    if cmd == "/scores":
        print("+ axis   positions  characters   mean copy mass contribution (pp)")
        for i, r in enumerate(data["axes"]):
            print(
                "+ %4d %10d %10d %10.3f"
                % (i + 1, r["position"], r["character"], r["mass_pp"])
            )
    elif cmd == "/axis" and arg.isdigit() and 1 <= int(arg) <= 24:
        show(int(arg) - 1)
    elif cmd == "/probe" and arg in checks:
        probe(arg)
    else:
        print(helptext)
