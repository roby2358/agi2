#!/usr/bin/env python3
"""Explore recorded neuron families without loading Daughter."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results.json").read_text())
RECOG = json.loads((HERE / "recognition.json").read_text())
HELP = "/swap   /families   /scores   /cues   /unit 0 33   /quit"


def show_family(key):
    f = DATA["families"][key]
    print("+", key, "output neighbors")
    print("+ Unit    Write    Input   Active   Within   Opens  Pronoun")
    for u in [int(key.split(".")[1])] + f["near"]:
        d = f["units"][str(u)]
        row = [
            d["cosine"],
            d["input_cosine"],
            d["activity"],
            d["within"],
            *d["features"][:2],
        ]
        print(f"+ {u:4} " + " ".join(f"{v:+7.3f}" for v in row))
    print(
        "+ Within controls for character identity. Opens and Pronoun are raw correlations."
    )


def show(line):
    if line == "/swap":
        swaps = json.loads((HERE / "swap.json").read_text())
        print("+ L1 recipient  Intervention     TV all   Pronouns   Other")
        for unit, record in swaps.items():
            for mode, row in record.items():
                print(
                    f"+ {unit:>7}       {mode:12}   {row['tv']:.5f}   {row['pronoun']:.5f}   {row['other']:.5f}"
                )
    elif line.startswith("/unit "):
        _, l, u = line.split()
        show_family(f"L{l}.{u}")
    elif line == "/families":
        for k, f in DATA["families"].items():
            print("+", k, "aligned", f["near"][:3], "opposed", f["near"][3:])
    elif line == "/scores":
        print("+ Mean TV from intact, smaller means closer")
        print(
            "+ Anchor    Mute     Swap   Distant   Family   Control   Induction change   Slot lead change"
        )
        for k, f in DATA["families"].items():
            a = f["arms"]
            vals = [
                a[name]["tv"]
                for name in ("anchor", "substitute", "distant", "family", "control")
            ]
            print(
                f"+ {k:5} "
                + " ".join(f"{v:8.5f}" for v in vals)
                + f"      {100*a['family']['induction_change'][0]:+6.3f} pp       {a['family']['lead_change'][0]:+7.4f} pp"
            )
    elif line == "/cues":
        print("+ Similarity of responses across all 128 anchors")
        print("+ Layer  Cue          Aligned  Opposed")
        for l, rec in RECOG.items():
            for cue, row in rec["summary"].items():
                print(
                    f"+   {l}    {cue:12} {row['aligned']:+7.3f}  {row['opposed']:+7.3f}"
                )
    else:
        print("+", HELP)


if __name__ == "__main__":
    print("+", HELP)
    while True:
        if sys.stdin.isatty():
            print("> ", end="", flush=True)
        line = sys.stdin.readline()
        if not line:
            break
        if not sys.stdin.isatty():
            print(">", line.strip())
        if line.strip() == "/quit":
            break
        try:
            show(line.strip())
        except (KeyError, ValueError):
            print("+ Choose a layer and anchor from /families.")
