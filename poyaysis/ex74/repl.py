#!/usr/bin/env python3
"""Play with the packed Q1 implementation."""

import sys

from packed import Packed


def emit(model, lines):
    if not lines:
        return
    red, blue = model(b"\n".join(lines))
    print(f"+ Circles by color   red {red}   blue {blue}")
    lines.clear()


def main():
    try:
        model = Packed("packed.so")
    except OSError as exc:
        raise SystemExit("Run just cc-packed to build the native library.") from exc
    lines = []
    if sys.stdin.isatty():
        print("+ Packed Q1 · /help for commands")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "")
        except EOFError:
            emit(model, lines)
            return
        if line in ("", "/run"):
            emit(model, lines)
        elif line == "/help":
            print(
                "+ Supply valid ex72 JSON with color and shape. No escapes or nesting."
            )
            print(
                "+ Blank line or /run counts circles by color. /clear resets. /quit exits."
            )
        elif line == "/clear":
            lines.clear()
        elif line == "/quit":
            return
        elif (
            line.startswith("/")
            or not line.isascii()
            or len(line) > 128
            or len(lines) >= 64
        ):
            print(
                "+ Expected 1–64 valid records, up to 128 ASCII bytes each. Try /help."
            )
        else:
            lines.append(line.encode("ascii"))


if __name__ == "__main__":
    main()
