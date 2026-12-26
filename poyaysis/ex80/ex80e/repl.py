#!/usr/bin/env python3
"""Inspect the saved experiment without either model installed."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    d = json.loads((ROOT / "results.json").read_text())
    w = json.loads((ROOT / "whitman.json").read_text())
    help_text = "+ /heads /effects /pair 琴 /lens 冬 /whitman /quit"
    print(help_text)
    for line in sys.stdin:
        cmd, _, char = line.strip().partition(" ")
        if cmd == "/quit":
            break
        if cmd == "/heads":
            print("+ Head   within   scalar   capture   projected   random basis")
            for k, r in d["heads"].items():
                print(
                    f"+ {k}   {r['within']:.3f}    {r['scalar_skill']:.3f}    {r['capture']:.3f}     {r['projected']:.3f}        {r['random'][0]:.3f}"
                )
        elif cmd == "/effects":
            print(
                "+ Same-clause cue effect, intact / removed / scalar / equal length / projected / reduced / outside"
            )
            c = d["causal"]
            for k in d["heads"]:
                print(
                    "+",
                    k,
                    *(
                        f"{c[name]['mean'][0]:.4f}"
                        for name in [
                            "intact",
                            k + "_zero",
                            k + "_scalar",
                            k + "_length",
                            k + "_oracle",
                            k + "_reduced",
                            k + "_outside",
                        ]
                    ),
                )
        elif (
            cmd in ("/pair", "/lens")
            and len(char) == 1
            and char in "".join(d["groups"])
        ):
            i = next(i for i, s in enumerate(d["groups"]) if char in s)
            if cmd == "/pair":
                print(
                    "+ Loss after removing the cue difference, same / next clause",
                    *d["groups"][2 * (i // 2) : 2 * (i // 2) + 2],
                )
                for k in d["heads"]:
                    print(
                        "+",
                        k,
                        *(
                            f"{v:+.4f}"
                            for v in d["causal"][k + "_zero"]["by_pair"][i // 2]
                        ),
                    )
            else:
                print(
                    "+ Direct write scores for group",
                    d["groups"][i],
                    "before downstream processing",
                )
                for k, r in d["heads"].items():
                    ranked = sorted(zip(r["lens"][i], d["groups"]), reverse=True)
                    print("+", k, *(f"{g} {v:+.3f}" for v, g in ranked[:3]))
        elif cmd == "/whitman":
            print("+ Mode            Bits      Cue effect at lags 0, 4, 12")
            for k, r in w["arms"].items():
                print(f"+ {k:14} {r['bits']:.4f}", *(f"{v:+.5f}" for v in r["cue"]))
        else:
            print(help_text)


if __name__ == "__main__":
    main()
