#!/usr/bin/env python3
"""Inspect BPE pieces, attention ablations and role neighbors."""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    python = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

import numpy as np
from heads import Reader

HELP = "Enter words or /heads zookeepers to remove heads. /quit exits."


def ablate(reader, word):
    tokens = reader.tokenizer.encode(word)
    if len(word.split()) != 1 or len(tokens.ids) not in (2, 3):
        raise ValueError("Try a two- or three-piece word such as waitress.")
    out = reader.forward(tokens.ids, np.array([len(tokens.ids) - 1]))
    for n in range(1, 4):
        active, _ = reader.decode(out, n)
        names = reader.words[reader.labels[active[0] > 0]]
        shown = ", ".join(names[:8]) or "none"
        label = "head" if n == 1 else "heads"
        noun = "match" if len(names) == 1 else "matches"
        yield f"{n} {label} · {len(names)} {noun} · {shown}"


def main():
    reader = Reader()
    print("+", HELP)
    try:
        while True:
            line = input("> ").strip()
            if not sys.stdin.isatty():
                print(line)
            cmd, _, arg = line.partition(" ")
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/help":
                print("+", HELP)
                continue
            if not line:
                continue
            try:
                rows = ablate(reader, arg) if cmd == "/heads" else reader.inspect(line)
                for result in rows:
                    print("+", result)
            except ValueError as exc:
                print("+", exc)
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
