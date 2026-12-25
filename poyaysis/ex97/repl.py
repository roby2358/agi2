#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from tokenizers import Tokenizer
from corpus import BUILD, encode, decode
from model import T, distribution, generate, load


def main():
    if not (BUILD / "loop.npz").exists():
        raise SystemExit("Run just cc-build first.")
    tok = Tokenizer.from_file(str(BUILD / "tokens.json"))
    model = load("loop")
    rng = np.random.default_rng(97)
    length = 96
    print("+ Whitman · Enter a line or /help")
    for raw in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/quit"):
        cmd, _, arg = raw.partition(" ")
        if cmd == "/help":
            print(
                "+ /model loop|untied|local|noff   /length N   /seed N   /inspect TEXT   /quit"
            )
        elif cmd == "/model" and arg in ("loop", "untied", "local", "noff"):
            model = load(arg)
            print("+", arg)
        elif cmd == "/length" and arg.isdigit() and 0 < int(arg) <= 2048:
            length = int(arg)
        elif cmd == "/seed" and arg.isdigit():
            rng = np.random.default_rng(int(arg))
        elif cmd == "/inspect":
            ids = np.array([encode(tok, arg)[-T:]])
            p, maps = distribution(ids, model, True, True)
            for i, a in enumerate(maps):
                j = int(a[0, -1].argmax())
                print(
                    f"+ pass {i//2+1} head {i%2} reads {tok.id_to_token(int(ids[0,j]))} at {j} ({a[0,-1,j]:.1%})"
                )
            for i in p[0, -1].argsort()[-5:][::-1]:
                print(f"+ {tok.id_to_token(int(i))} {p[0,-1,i]:.2%}")
        elif cmd.startswith("/"):
            print("+ Try /help")
        else:
            ids = generate(encode(tok, raw), model, rng, length, True)
            print(decode(tok, ids))


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
