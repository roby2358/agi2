#!/usr/bin/env python3
"""Run one compiled query on a batch of valid NDJSON lines."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

import torch

from model import Q1, SCHEMA, compile_query, frame

HELP = """Enter one valid flat JSON object per line. Blank line or /run counts the batch.
Required color (red or blue) and shape (circle, square or triangle).
Optional note and tag. No escapes. Maximum 64 records of 128 ASCII bytes.
Malformed JSON is outside the model contract and may give silent errors.
/query color shape circle   Count colors where shape equals circle
/query shape color red      Count shapes where color equals red
/clear discards the batch. /quit exits."""


def say(message):
    for line in message.splitlines():
        print("+", line)


def display(spec):
    say(f"Count {spec['group_by']} where {spec['where_field']} = {spec['equals']}")


def count(model, spec, lines):
    if not lines:
        return
    rows = model(frame(b"\n".join(lines)))
    say(f"Records {rows.tolist()}")
    counts = rows.sum(0).round().int().tolist()
    say(
        "  ".join(
            f"{key} {value}" for key, value in zip(SCHEMA[spec["group_by"]], counts)
        )
    )
    lines.clear()


def session():
    spec = Q1
    model = compile_query(spec, torch.float64)
    lines = []
    if sys.stdin.isatty():
        say("JSON transformer · /help for commands")
    display(spec)
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "")
        except EOFError:
            count(model, spec, lines)
            return
        try:
            if not line or line == "/run":
                count(model, spec, lines)
            elif line == "/quit":
                return
            elif line == "/clear":
                lines.clear()
            elif line == "/help":
                say(HELP)
            elif line.startswith("/query "):
                _, g, p, v = line.split()
                new = {"group_by": g, "where_field": p, "equals": v}
                model = compile_query(new, torch.float64)
                spec = new
                display(spec)
            elif line.startswith("/"):
                say("Unknown command. Type /help.")
            elif len(lines) >= 64 or len(line) > 128 or not line.isascii():
                say("Check batch size and ASCII line length.")
            else:
                lines.append(line.encode("ascii"))
        except ValueError as exc:
            say(str(exc))


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        session()
