#!/usr/bin/env -S uv run --locked python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import numpy as np
from construction import Memory, Writer
from construction import BUILD


def main():
    state = Memory()
    writer = Writer()
    length = 96
    catalogs = {}
    rng = np.random.default_rng(97)
    print("+ Whitman · event memory · /help")
    for raw in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/exit"):
        cmd, _, arg = raw.partition(" ")
        if cmd == "/help":
            print("+ /record TEXT   /clear   /registry   /solve TEXT   /inspect TEXT")
            print(
                "+ /length N   /seed N   /catalog OPENING   /catalog-of OPENING   /exit"
            )
        elif cmd == "/clear":
            state = Memory()
            print("+ Records cleared.")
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
        elif cmd == "/length" and arg.isdigit() and 0 < int(arg) <= 2048:
            length = int(arg)
        elif cmd == "/seed" and arg.isdigit():
            rng = np.random.default_rng(int(arg))
        elif cmd.startswith("/") and cmd not in (
            "/record",
            "/solve",
            "/inspect",
            "/registry",
        ):
            print("+ Try /help")
        else:
            try:
                if cmd == "/record":
                    if arg:
                        state = state.scan(arg, writer)
                    print(
                        "+ Records",
                        sorted(
                            (n, v, o)
                            for n, events in state.events.items()
                            for v, o in events
                        ),
                    )
                elif cmd == "/registry":
                    registry = json.loads((BUILD / "registry.json").read_text())
                    print(
                        "+ Partition · weighting · identity / next / content loss (bits) · TV"
                    )
                    for name, row in registry.items():
                        for prior in ("frequency", "equal"):
                            r = row[prior]
                            print(
                                f"+ {name} · {prior} · {r['identity_bits']:.3f} / {r['grammar_bits']:.3f} / {r['semantic_bits']:.3f} · {r['mean_tv']:.3f}"
                            )
                elif cmd in ("/solve", "/inspect"):
                    writer.inspect(arg, state)
                else:
                    print(writer.draw(raw, state, rng, length))
            except ValueError as err:
                print("+", err)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
