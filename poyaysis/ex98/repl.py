#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from lexical import OUT, draw, load_head, tokenizer
import numpy as np
from corpus import START, decode, encode
from model import load, generate


def inspect(tok, head, word):
    ids = [START]
    for piece in tok.encode(word).ids:
        ids.append(piece)
        legal = np.flatnonzero(head.allowed(ids))
        names = " ".join(tok.id_to_token(int(t)) for t in legal[:12])
        print(
            f"+ {tok.id_to_token(piece)} → {len(legal)} choices · {names}"
            + (" …" if len(legal) > 12 else "")
        )


def main():
    if not (OUT / "head.npz").exists():
        raise SystemExit("Run just cc-build first.")
    tok = tokenizer()
    head = load_head(tok)
    model = load("loop")
    rng = np.random.default_rng(9700)
    length = 128
    mode = "lexical"
    print("+ Whitman · lexical head on · /help")
    for line in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/quit"):
        cmd, _, arg = line.partition(" ")
        if cmd == "/help":
            print(
                "+ /inspect WORD   /mode lexical|original   /seed N   /length N   /quit"
            )
        elif cmd == "/mode" and arg in ("lexical", "original"):
            mode = arg
            print("+", mode)
        elif cmd == "/inspect" and arg:
            try:
                inspect(tok, head, arg.lower())
            except ValueError:
                print("+ This prefix is outside the construction lexicon.")
        elif cmd == "/seed" and arg.isdigit():
            rng = np.random.default_rng(int(arg))
        elif cmd == "/length" and arg.isdigit() and 0 < int(arg) <= 2048:
            length = int(arg)
        elif cmd.startswith("/"):
            print("+ Try /help")
        else:
            prompt = encode(tok, line)
            if mode == "lexical":
                ids = draw(prompt, model, head, rng, length)
            else:
                ids = generate(prompt, model, rng, length, True)
            print(decode(tok, ids))


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
