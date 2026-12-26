#!/usr/bin/env -S uv run --locked python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from dual import Dual

HELP = """/themes sea death   choose one or two content words
/themes off         return to D
/mode sum           reward either theme (default)
/mode product       reward overlap
/abstain on|off     ignore weak evidence (default off)
/passes 2           0 for fixed cues, 1–8 for contextual queries
/seed 9700          restart this seed for each prompt
/length 96          generate 1–512 tokens
/show               show settings
/quit               exit
Enter a fresh prompt such as i see the"""


def main():
    engine = Dual()
    cues = ["sea", "death"]
    mode = "sum"
    options = {"passes": 2, "seed": 9700, "length": 96}
    bounds = {"passes": (0, 8), "seed": (0, 2**63 - 1), "length": (1, 512)}
    print("+ Whitman · sea death · /help")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not line:
            continue
        cmd, *args = line.split()
        try:
            if cmd == "/quit":
                break
            if cmd == "/help":
                print(HELP)
                continue
            if not cmd.startswith("/"):
                print(engine.generate(line, cues, mode, **options)[0])
                continue
            if cmd == "/themes" and args:
                new = [] if args == ["off"] else args
                engine.setup(new)
                cues = new
            elif cmd == "/abstain" and args in (["on"], ["off"]):
                engine.abstain = args == ["on"]
            elif cmd == "/mode" and args in (["sum"], ["product"]):
                mode = args[0]
            elif cmd[1:] in bounds and len(args) == 1:
                lo, hi = bounds[cmd[1:]]
                value = int(args[0])
                if not lo <= value <= hi:
                    raise ValueError(f"Expected {lo}–{hi}.")
                options[cmd[1:]] = value
            elif cmd != "/show":
                raise ValueError("Try /help.")
            print(
                "+",
                " ".join(cues) or "off",
                mode,
                "abstain=on" if engine.abstain else "abstain=off",
                *(f"{k}={v}" for k, v in options.items()),
            )
        except ValueError as error:
            print("+", error)


if __name__ == "__main__":
    main()
