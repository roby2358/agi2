#!/usr/bin/env -S uv run --locked python
import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from experience import SENSES
from lexical import prompt_read, apply_read, draw, load_head, tokenizer, votes
from corpus import BUILD, START, encode, decode
from model import (
    bridge_votes,
    transfer_votes,
    construction_votes,
    WINDOW,
    load,
    poem_state,
)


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
    if (
        "role_counts" not in model
        or "bridge_ptr" not in model
        or "transition" not in model
        or "addresses" not in model
        or len(model["keys"]) != 2
    ):
        raise SystemExit(
            "Run just cc-build to compile signed roles and sparse bridge values."
        )
    rng = np.random.default_rng(97)
    length = 96
    experience = True
    policy, odds = "native", 1.0
    print(
        f"+ Whitman · 64-D keys · sparse bridge · {model['pair_rule']} pair scores · short + bridge + long · Enter a line or /help"
    )
    for raw in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/exit"):
        cmd, _, arg = raw.partition(" ")
        if cmd == "/help":
            print(
                "+ /length N   /seed N   /inspect TEXT   /lexicon WORD   /copy native|boundary ODDS   /exit"
            )
            print(
                "+ /experience auto|off   Use | between event lines and the question."
            )
            print(
                "+ the mother heard the birds | the father saw the birds | the mother remembers the"
            )
            print("+ the song goes from the mother to the father | who gave the song")
        elif cmd == "/experience":
            if arg and arg not in ("auto", "off"):
                print("+ Use /experience auto|off")
                continue
            if arg:
                experience = arg == "auto"
            print("+ Experience", "auto" if experience else "off")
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
            history = encode(tok, arg.replace("|", "\n"))
            ids = history[-WINDOW:]
            legal = head.allowed(ids)
            p, maps, mass, shares = votes(history, model, legal, policy, odds)
            participant, event = prompt_read(history, model, head, experience)
            updated = apply_read(p, model, participant, event, history[-1])
            if participant is not None:
                print("+ Role read", tok.id_to_token(int(participant)))
            if event is not None:
                print(f"+ Experience {SENSES[event]} until newline")
            if participant is not None or event is not None:
                print(f"+ Probability shifted {0.5*np.abs(updated-p).sum():.2%}")
            else:
                print("+ No active role or experience")
            p = updated
            trace = poem_state(np.array(history)[None], model)[0, -1]
            association, advance = construction_votes(trace, model)
            for label, score in (
                ("Association", association),
                ("Continuation", advance),
                (
                    "Bridge",
                    bridge_votes(
                        np.asarray([ids]), maps[3], trace[None, None], model, True
                    )[0, 0],
                ),
                (
                    "Transfer",
                    transfer_votes(
                        np.asarray([ids]), maps[3], model["transition"], True
                    )[0, 0],
                ),
            ):
                eligible = np.flatnonzero(legal & (score > 0))
                best = eligible[np.argsort(-score[eligible])[:5]]
                print(
                    f"+ {label} votes",
                    *(f"{tok.id_to_token(int(i))} {score[i]:+.2f}" for i in best),
                )
            print(
                f"+ Copy mass before role and experience {mass:.3%} · {policy} · odds ×{odds:g}"
            )
            if mass:
                j = int(shares.argmax())
                print(
                    f"+ Leading source {j} {tok.id_to_token(ids[j])} · {shares[j]:.2%} of copy votes"
                )
            for name, a in zip(
                ("Short · first", "Long · first", "Short · second", "Long · second"),
                maps,
                strict=True,
            ):
                if not a[0, -1].any():
                    print(f"+ {name} has no earlier tokens")
                    continue
                j = int(a[0, -1].argmax())
                print(
                    f"+ {name} reads {tok.id_to_token(int(ids[j]))} at {j} (lag {len(ids)-1-j}, {a[0,-1,j]:.1%})"
                )
            for i in p.argsort()[-5:][::-1]:
                if not p[i]:
                    break
                print(f"+ {tok.id_to_token(int(i))} {p[i]:.2%}")
        elif cmd.startswith("/"):
            print("+ Try /help")
        else:
            ids = draw(
                encode(tok, raw.replace("|", "\n")),
                model,
                head,
                rng,
                length,
                policy,
                odds,
                experience=experience,
            )
            print(decode(tok, ids))


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
