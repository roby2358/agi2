#!/usr/bin/env -S uv run --locked python
import sys
import numpy as np
from recognize import measure, model


def main():
    terms, embedding, transforms = model()
    ids = {t: i for i, t in enumerate(terms)}
    print("+ Enter call | answer | alternative or /help")
    print("+ Mean/max compare transformed embeddings. Joins score ordered pairs.")
    print("+ T1 1 · T2 1–5 · T3 6–16 · T4 1–64")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").lower().strip()
        except EOFError:
            break
        if line == "/exit":
            break
        parts = [[ids.get(w, 0) for w in s.split()] for s in line.split("|")]
        if (
            len(parts) != 3
            or not all(parts)
            or len(parts[1]) != len(parts[2])
            or len(parts[1]) < 2
            or len(parts[0]) + len(parts[1]) < 7
        ):
            print(
                "+ call | answer | alternative · use equal answer lengths ≥2, total call + answer ≥7, no punctuation. /exit"
            )
            continue
        if any(0 in p for p in parts):
            print("+ Unknown words mapped to <unk>.")
        values = measure(
            embedding, transforms, np.array(parts[:1]), np.array([parts[1:]]), terms
        )
        print("+ metric       answer   alternative")
        for name, rows in values.items():
            a, b = rows[0]
            print(f"+ {name:10} {a:9.5f} {b:9.5f}")


if __name__ == "__main__":
    main()
