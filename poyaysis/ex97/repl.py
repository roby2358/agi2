#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from lexical import draw, load_head, tokenizer, votes
from corpus import BUILD, START, encode, decode
from model import WINDOW, load, poem_state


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
    if not all(
        (BUILD / name).exists() for name in ("tokens.json", "loop.npz", "head.npz")
    ):
        raise SystemExit("Run just cc-build first.")
    tok = tokenizer()
    head = load_head(tok)
    model = load("loop")
    if "topics" not in model:
        raise SystemExit("Run just cc-build to compile the three 64-dimensional heads.")
    rng = np.random.default_rng(97)
    length = 96
    policy, odds = "native", 1.0
    print(
        f"+ Whitman · 3 × 64 · {model['pair_rule']} PMI · persistent middle head · Enter a line or /help"
    )
    for raw in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/exit"):
        cmd, _, arg = raw.partition(" ")
        if cmd == "/help":
            print(
                "+ /length N   /seed N   /inspect TEXT   /lexicon WORD   /copy native|boundary ODDS   /exit"
            )
        elif cmd == "/copy":
            if arg:
                try:
                    name, value = arg.split()
                    value = float(value)
                    if (
                        name not in ("native", "boundary")
                        or not np.isfinite(value)
                        or value < 0
                    ):
                        raise ValueError
                    policy, odds = name, value
                except ValueError:
                    print(
                        "+ Use /copy native|boundary ODDS with a finite nonnegative multiplier."
                    )
                    continue
            print(f"+ Lexical copy {policy}, odds ×{odds:g}")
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
            history = encode(tok, arg)
            ids = history[-WINDOW:]
            legal = head.allowed(ids)
            p, maps, mass, shares = votes(history, model, legal, policy, odds)
            trace = poem_state(np.array(history)[None], model)[0, -1]
            score = model["topics"] @ trace
            eligible = np.flatnonzero(legal & (score > 0))
            best = eligible[np.argsort(-score[eligible])[:5]]
            print(
                "+ Middle theme matches",
                *(f"{tok.id_to_token(int(i))} {score[i]:.2f}" for i in best),
            )
            print(f"+ Copy mass {mass:.3%} · {policy} · odds ×{odds:g}")
            if mass:
                j = int(shares.argmax())
                print(
                    f"+ Leading source {j} {tok.id_to_token(ids[j])} · {shares[j]:.2%} of copy votes"
                )
            for name, a in zip(
                (
                    "Short 1–2",
                    "Middle 1–5 · first",
                    "Pair 1–256",
                    "Middle 1–5 · second",
                ),
                [*maps[:3], maps[4]],
            ):
                if not a[0, -1].any():
                    print(f"+ {name} has no earlier tokens")
                    continue
                j = int(a[0, -1].argmax())
                print(
                    f"+ {name} reads {tok.id_to_token(int(ids[j]))} at {j} (lag {len(ids)-1-j}, {a[0,-1,j]:.1%})"
                )
            for i in p.argsort()[-5:][::-1]:
                print(f"+ {tok.id_to_token(int(i))} {p[i]:.2%}")
        elif cmd.startswith("/"):
            print("+ Try /help")
        else:
            ids = draw(encode(tok, raw), model, head, rng, length, policy, odds)
            print(decode(tok, ids))


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
