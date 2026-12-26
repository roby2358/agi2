#!/usr/bin/env -S uv run --locked python
"""Read a matched pair, then inspect word and phrase odds."""
import sys
import json
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "ex97g"))
from memory import ARMS, SCENES, PEOPLE, DELAYS, ROOT, paired, np


def show(ps, scene, delay, who, reverse):
    print("+ Odds of", *SCENES[scene][1], "(first over second)")
    for text, gaps, first in paired(ps, scene, reverse, who, delay):
        print("+", text.replace(DELAYS["far"], " [...]"))
        print("+ arm            first    second   word odds   phrase odds")
        for name, odds, p in zip(ARMS, np.exp(gaps), first):
            print(
                f"+ {name:12} {p[0]:8.4%} {p[1]:8.4%} {odds[0]:10.4f} {odds[1]:12.4f}"
            )


def main():
    help_text = "Enter birds, modal or rain. /pair 1–6, /who 1|2, /reverse, /delay near|line|far, /sample 1–8, /quit"
    print("+", help_text)
    ps, who, reverse, delay = PEOPLE[0], 0, False, "near"
    for i, names in enumerate(PEOPLE, 1):
        print("+", i, *names)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        cmd, _, arg = line.partition(" ")
        if cmd == "/quit":
            break
        if line in SCENES:
            show(ps, line, delay, ps[who], reverse)
        elif cmd == "/delay" and arg in DELAYS:
            delay = arg
        elif cmd == "/pair" and arg in list("123456"):
            ps = PEOPLE[int(arg) - 1]
        elif cmd == "/who" and arg in ["1", "2"]:
            who = int(arg) - 1
        elif cmd == "/reverse":
            reverse = not reverse
        elif cmd == "/sample" and arg in list("12345678"):
            for text, draws in json.loads((ROOT / "samples.json").read_text()).items():
                print("+", text, draws["parsed"][int(arg) - 1])
        else:
            print("+", help_text)


if __name__ == "__main__":
    main()
