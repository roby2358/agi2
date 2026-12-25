#!/usr/bin/env python3
"""Explore recorded comparisons or trace a signed sum for a new prompt."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results.json").read_text())
HELP = "/scores   /controls   /group 33   /trace 0 今夜的月   /quit"


def scores():
    print("+ Levels    FFN0 write   All four   TV all   All vs exact")
    for limit in (1, 3, 7, 15, 31, 63):
        models = DATA["models"]
        one = models[f"roles-{limit}"]["discrete"]
        all_four = models[f"all-{limit}"]
        d = all_four["discrete"]
        print(
            f"+ {2*limit+1:4}       {one['top']:8.3%}   {d['top']:8.3%}   "
            f"{d['tv']:.5f}   {all_four['exact']['top']:.3%}"
        )
    print("+ First two agreement columns use the original discrete simulator.")


def controls():
    print("+ Edit                  Earlier   Current   Boundary")
    for name, row in zip(
        (
            "Repeat query",
            "Pronoun",
            "Move comma",
            "Other earlier",
            "Other current",
            "Swap Hanzi",
        ),
        DATA["relative_write_change"],
    ):
        print(f"+ {name:19} " + " ".join(f"{v:9.3f}" for v in row))
    print("+ Entries are relative changes in FFN0's write when a path is removed.")


def trace(row, prompt):
    if not Path("build/probe").exists():
        print("+ Run just build for live traces.")
        return
    import numpy as np
    from factors import compile_program, activations, ROLES

    vocab = json.loads(Path("../ex76/config.json").read_text())["vocab"]
    codes = {c: i for i, c in enumerate(vocab)}
    ids = [codes.get(c, 1) for c in "~" + prompt.lstrip("~")]
    if len(ids) > 128:
        raise ValueError
    weights, acts = activations(np.array([ids]))
    act = acts[0]
    roles = np.zeros(128, dtype="u1")
    for g, name in enumerate(ROLES):
        roles[DATA["groups"][name]] = g
    program, _ = compile_program(weights[0], roles, 3)
    routes = np.frombuffer(program, "i1", 128 * 128, 128).reshape(128, 128)[row]
    scales = np.frombuffer(program, "<f8", offset=128 + 128 * 128).reshape(128, 3)[row]
    print("+ FFN0 output coordinate", row, "at", prompt[-1])
    print("+ Path        Bin 1     Bin 2     Bin 3     Scale     Write")
    total = 0
    for g, name in enumerate(("Earlier", "Current", "Boundary")):
        bins = [
            act[(roles == g) & (routes == b)].sum()
            - act[(roles == g) & (routes == -b)].sum()
            for b in (1, 2, 3)
        ]
        write = sum((i + 1) * v for i, v in enumerate(bins)) * scales[g]
        print(f"+ {name:9} " + " ".join(f"{v:9.5f}" for v in (*bins, scales[g], write)))
        total += write
    print(f"+ Seven levels {total:.6f}   Original {weights[0][row]@act:.6f}")


def run(line):
    if line == "/scores":
        scores()
    elif line == "/controls":
        controls()
    elif line.startswith("/group "):
        unit = int(line.split()[1])
        for name, units in DATA["groups"].items():
            if unit in units:
                print(f"+ Unit {unit}   {name} probe group (provisional label)")
                return
        raise ValueError
    elif line.startswith("/trace "):
        _, row, prompt = line.split(maxsplit=2)
        if not 0 <= int(row) < 128:
            raise ValueError
        trace(int(row), prompt)
    else:
        print("+", HELP)


if __name__ == "__main__":
    os.chdir(HERE)
    print("+", HELP)
    while True:
        try:
            line = (
                input("> ").strip() if sys.stdin.isatty() else next(sys.stdin).strip()
            )
            if line == "/quit":
                break
            if not sys.stdin.isatty():
                print(">", line)
            run(line)
        except (EOFError, StopIteration):
            break
        except (ValueError, IndexError):
            print("+", HELP)
