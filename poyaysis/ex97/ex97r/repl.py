#!/usr/bin/env -S uv run --locked python
import os
import sys
import json
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.extend(
    str(Path(__file__).resolve().parents[1] / folder) for folder in ("ex97q", "ex97g")
)
import numpy as np
from joint import ROOT, BUILD, codec, draw, channels, combine, ARMS

HELP = "/mode " + "|".join(ARMS) + ", /solve TEXT, /seed N, /scores, a prompt or /quit"


def inspect(text, maps):
    values = channels([0] + codec.encode(text), maps)
    p, q = [combine(values, maps, a) for a in ("base", "joint")]
    print("+  base    joint   topic    role  candidate")
    for i in np.argsort(-q)[:10]:
        print(
            f"+ {p[i]:6.2%} {q[i]:7.2%} {values[2][i]:+7.3f} {values[3][i]:+7.3f}  {codec.labels[i]!r}"
        )


def scores():
    r = json.loads((ROOT / "results.json").read_text())
    print("+ mode      order    fresh bits")
    for j, name in enumerate(r["arms"]):
        print(
            f"+ {name:9} {r['order_win']['mean'][j]:6.2%} {r['fresh_bits']['mean'][j]:10.3f}"
        )


def main():
    path = BUILD / "maps.npz"
    if not path.exists():
        sys.exit("Run just cc-run first.")
    with np.load(path) as data:
        maps = dict(data)
    arm, seed = "joint", 972101
    print("+", HELP)
    while True:
        try:
            s = input("> ").strip()
        except EOFError:
            break
        cmd, _, arg = s.partition(" ")
        if cmd == "/quit":
            break
        if cmd == "/mode" and arg in ARMS:
            arm = arg
            print("+", arm)
        elif cmd == "/seed" and arg.isdecimal():
            seed = int(arg)
            print("+", seed)
        elif cmd == "/scores":
            scores()
        elif (cmd == "/solve" and arg) or (s and not s.startswith("/")):
            try:
                if cmd == "/solve":
                    inspect(arg, maps)
                else:
                    print(codec.decode(draw(s, seed, arm, maps)))
            except ValueError:
                print("+ Try lower-case words in the D vocabulary.")
        else:
            print("+", HELP)


if __name__ == "__main__":
    main()
