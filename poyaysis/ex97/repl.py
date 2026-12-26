#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from lexical import draw, load_head, tokenizer
from corpus import BUILD, START, encode, decode
from model import T, distribution, load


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
    if not all((BUILD / name).exists() for name in ("loop.npz", "head.npz")):
        raise SystemExit("Run just cc-build first.")
    tok = tokenizer()
    head = load_head(tok)
    model = load("loop")
    rng = np.random.default_rng(97)
    length = 96
    catalogs = {}
    print("+ Whitman · lexical head · Enter a line or /help")
    for raw in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/quit"):
        cmd, _, arg = raw.partition(" ")
        if cmd == "/help":
            print(
                "+ /model loop|untied|local|noff   /length N   /seed N   /inspect TEXT   /lexicon WORD   /catalog OPENING   /catalog-of OPENING   /quit"
            )
        elif cmd in ("/catalog", "/catalog-of"):
            from catalog import Catalog

            try:
                if cmd not in catalogs:
                    catalogs[cmd] = Catalog(cmd)
                print(catalogs[cmd].draw(arg, rng))
            except FileNotFoundError:
                print("+ Run just cc-catalog first.")
            except ValueError as err:
                print("+", err)
        elif cmd == "/model" and arg in ("loop", "untied", "local", "noff"):
            model = load(arg)
            print("+", arg)
        elif cmd == "/length" and arg.isdigit() and 0 < int(arg) <= 2048:
            length = int(arg)
        elif cmd == "/seed" and arg.isdigit():
            rng = np.random.default_rng(int(arg))
        elif cmd == "/lexicon" and arg:
            try:
                inspect(tok, head, arg.lower())
            except ValueError:
                print("+ This prefix is outside the construction lexicon.")
        elif cmd == "/inspect":
            ids = np.array([encode(tok, arg)[-T:]])
            p, maps = distribution(ids, model, True, True)
            p *= head.allowed(ids[0])
            p /= p.sum()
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
            ids = draw(encode(tok, raw), model, head, rng, length)
            print(decode(tok, ids))


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
