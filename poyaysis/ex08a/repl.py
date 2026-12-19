#!/usr/bin/env python3
"""Explore the kingdom projection without a second world."""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    python = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

from experiment import (
    CORE,
    REL,
    VISITS,
    classes,
    discover,
    errors,
    kingdom,
    swap_destinations,
)
import numpy as np

HELP = """Type an entity such as governor 2 to apply F. /roles lists equal images.
/follow governs governor 2 compares both paths. /swap exchanges two destinations.
/visits includes individual visits. /clean restores the original nine relations.
/help repeats this guide. /quit exits."""


def show(names, vector):
    matches = np.flatnonzero(abs(vector) > 1e-9)
    if not len(matches):
        return "zero"
    weight = vector[matches[0]]
    if np.allclose(vector[matches], weight):
        members = ", ".join(sorted(names[matches]))
        if np.isclose(weight, 1):
            return members
        if np.isclose(weight * len(matches), 1):
            return f"average({members})"
    return " + ".join(f"{vector[i]:.3g} × {names[i]}" for i in matches)


def main():
    original, names = kingdom(0)
    print(HELP)
    line = "/clean"
    try:
        while True:
            cmd, _, arg = line.partition(" ")
            if cmd in ("/quit", "/exit"):
                break
            if cmd in ("/clean", "/swap", "/visits"):
                ops = swap_destinations(original, names) if cmd == "/swap" else original
                selected = ops if cmd == "/visits" else ops[CORE]
                f, history = discover(selected)
                print("+ Dimensions during discovery:", " → ".join(map(str, history)))
                print(f"+ Visits commutation error: {errors(f,ops)[VISITS]:.4f}")
            elif cmd == "/roles":
                group = classes(f)
                for members in sorted(
                    ", ".join(sorted(names[group == k])) for k in np.unique(group)
                ):
                    print("+", members)
            elif cmd == "/follow":
                verb, _, name = arg.partition(" ")
                if verb in REL and name in names:
                    t = ops[REL.index(verb)]
                    i = list(names).index(name)
                    print("+ Act then project:", show(names, f @ t[:, i]))
                    print("+ Project then act:", show(names, t @ f[:, i]))
                else:
                    print(
                        "+ Try /follow governs governor 2. Relations:", ", ".join(REL)
                    )
            elif line in names:
                print("+", show(names, f[:, list(names).index(line)]))
            else:
                print(HELP)
            line = input("> ").strip().lower()
            if not sys.stdin.isatty():
                print(line)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
