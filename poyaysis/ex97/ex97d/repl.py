#!/usr/bin/env -S uv run --locked python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import sys
import numpy as np
from residual import Whitman, MODES, ROOT

HELP = """/mode off|post|mean|dual|gated|matched
/inspect PROMPT     see which next tokens gain or lose probability
/length 96          sample 1–512 tokens
/seed 9700          reset for each prompt
/scores             show saved measurements
/quit               exit
Enter a fresh line to generate a continuation."""


def scores():
    try:
        held, neutral, paired = [
            json.loads((ROOT / file).read_text())
            for file in ("held.json", "neutral.json", "paired.json")
        ]
    except FileNotFoundError:
        print("+ Run just cc-run to generate scores.")
        return
    print("+ Mode       Bits    Fresh    Line gap   Both /20")
    for mode in MODES:
        r = held["scores"][mode]
        gap = neutral[mode]["stats"]["gap"]
        both = paired[mode]["stats"]["both"]
        print(
            f"+ {mode:8} {r['all']['bits']:7.3f} {r['fresh']['bits']:7.3f} {gap:10.4f} {both:7}"
        )


def inspect(engine, text, mode):
    p, s, q, base = engine.predict(engine.prompt(text), mode)
    print(
        f"+ {mode} · {s['heads']} active · TV {s['tv']:.4f} · pointer before post-processing {s['copy']:.2%}"
    )
    for names in engine.labels(q):
        print("+ Nearby words", ", ".join(names))
    print("+ Token                   D    Selected")
    for i in dict.fromkeys(
        [base.argmax(), p.argmax(), *np.argsort(-abs(p - base))[:5]]
    ):
        print(f"+ {engine.codec.labels[i]!r:17} {base[i]:8.3%} {p[i]:8.3%}")


def main():
    engine = Whitman()
    mode, seed, length = "gated", 9700, 96
    print("+ Whitman · gated residual · /help")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        try:
            if cmd == "/quit":
                break
            if cmd == "/help":
                print(HELP)
            elif cmd == "/scores":
                scores()
            elif cmd == "/inspect":
                inspect(engine, arg, mode)
            elif cmd == "/mode" and arg in MODES:
                mode = arg
                print("+", mode)
            elif cmd == "/length" and 1 <= int(arg) <= 512:
                length = int(arg)
                print("+ Length", length)
            elif cmd == "/seed" and 0 <= int(arg) < 2**63:
                seed = int(arg)
                print("+ Seed", seed)
            elif cmd.startswith("/"):
                print("+ Try /help.")
            else:
                print(engine.write(line, mode, seed, length)[0])
        except ValueError as error:
            print("+", error)


if __name__ == "__main__":
    main()
