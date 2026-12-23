#!/usr/bin/env python3
"""Try one or both queries over valid ex72 NDJSON."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])
sys.path.insert(0, str(HERE.parent))

import torch
from ex72.model import frame

from extend import BUILD, original

HELP = """Enter one valid flat object per line. Blank line or /run evaluates the batch.
Required fields are color (red or blue) and shape (circle, square or triangle).
Optional note and tag hold strings up to 32 characters. No escapes.
Use 1–64 records of at most 128 ASCII bytes. JSON validity is assumed.
/base uses the original Q1 only. /parallel adds Q2 on the same features.
/attention retrieves Q2 from field slots. /clear drops the batch. /quit exits."""


def say(text):
    for line in text.splitlines():
        print("+", line)


def evaluate(model, lines):
    if not lines:
        return
    result = model(frame(b"\n".join(lines)))
    rows = result if isinstance(result, tuple) else (result,)
    names = ("Q1  circles by color", "Q2  red records by shape")
    labels = (("red", "blue"), ("circle", "square", "triangle"))
    for name, keys, matrix in zip(names, labels, rows):
        totals = matrix.sum(0).round().int().tolist()
        say(name + "   " + "   ".join(f"{k} {v}" for k, v in zip(keys, totals)))
    lines.clear()


def session():
    base = original("float64")
    models = {
        "/base": base,
        **{"/" + k: build(base).eval() for k, build in BUILD.items()},
    }
    model = models["/parallel"]
    if sys.stdin.isatty():
        say("Ex73 · Q1 + Q2 · /help for commands")
    lines = []
    while True:
        try:
            text = input("> " if sys.stdin.isatty() else "")
        except EOFError:
            evaluate(model, lines)
            return
        if text in models:
            model = models[text]
            say(text[1:])
        elif text in ("", "/run"):
            evaluate(model, lines)
        elif text == "/quit":
            return
        elif text == "/clear":
            lines.clear()
        elif text == "/help":
            say(HELP)
        elif text.startswith("/"):
            say("Unknown command. Type /help.")
        elif len(lines) >= 64 or len(text) > 128 or not text.isascii():
            say("Check batch size and ASCII line length.")
        else:
            lines.append(text.encode("ascii"))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        session()
