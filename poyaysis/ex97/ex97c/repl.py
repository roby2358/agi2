#!/usr/bin/env -S uv run --locked python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from discover import Discovery, MODES

HELP = """/mode independent   two heads attending separately (default)
/mode split         divide each token between heads
/mode product       split and favor shared neighbors
/mode mean          one semantic average
/mode off           D alone
/trace on|off       show nearby words every 16 tokens
/length 96          1–512 tokens
/seed 9700          repeat the seed with each new prompt
/quit               exit
Enter a line. Themes emerge from its words and the continuation."""


def main():
    d = Discovery()
    mode = "independent"
    trace = True
    seed, length = 9700, 96
    print("+ Whitman · inferred themes · /help")
    while True:
        try:
            text = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not text:
            continue
        try:
            if text == "/quit":
                break
            if text == "/help":
                print(HELP)
                continue
            if text.startswith("/"):
                cmd, _, arg = text.partition(" ")
                if cmd == "/mode" and arg in MODES:
                    mode = arg
                elif cmd == "/trace" and arg in ("on", "off"):
                    trace = arg == "on"
                elif cmd == "/seed" and 0 <= int(arg) < 2**63:
                    seed = int(arg)
                elif cmd == "/length" and 1 <= int(arg) <= 512:
                    length = int(arg)
                else:
                    raise ValueError("Try /help.")
                print(f"+ {mode} · seed {seed} · length {length} · trace {trace}")
                continue
            poem, _, track = d.write(text, mode, seed, length)
            print(poem)
            if trace and mode != "off":
                for i, q in enumerate(track):
                    labels = " | ".join(", ".join(group) for group in d.labels(q))
                    print(f"+ {min(16*i,length):3}  {labels or 'waiting for content'}")
        except ValueError as error:
            print("+", error)


if __name__ == "__main__":
    main()
