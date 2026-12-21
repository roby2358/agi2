#!/usr/bin/env python3
"""Inspect prefixes of ex69's finite language."""

import json
import sys
from pathlib import Path

from model import build, words


def distribution(counts):
    total = sum(counts.values())
    return "  ".join(f"{w} {n / total:.1%}" for w, n in sorted(counts.items()))


def inspect(index, line):
    state = index.all
    prefix = words(line)
    print(f"+ {index.total} possible texts")
    for i, w in enumerate(prefix):
        old = state
        if w == "*" and i < len(index.masks):
            continue
        state = index.step(old, i, w)
        print(f"+ {w:9} {state.bit_count():5} remain")
        if not state:
            print("+ No match. Expected", distribution(index.counts(old, i)))
            return
    print("+ Next", distribution(index.counts(state, len(prefix))))
    if len(prefix) <= 17:
        print("+ Answer noun", distribution(index.counts(state, 17)))


def chat():
    _, rules, index = build()
    print("+ ex69 · Type /help or enter a prefix. Each line starts fresh.")
    for_prompt = sys.stdin.isatty()
    while True:
        try:
            line = input("> " if for_prompt else "").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if not for_prompt:
            print(">", line)
        if line == "/quit":
            break
        if line == "/rules":
            for fields, table in rules:
                print("+ Cue positions", *(i + 1 for i in fields))
                for k, v in sorted(table.items()):
                    print("+", " ".join(k), "copies word", v + 1)
        elif line == "/scores":
            report = json.loads(Path(__file__).with_name("results.json").read_text())
            for name, m in report["metrics"].items():
                print(
                    f"+ {name:17} top 1 {m['top1']:.2%}   coverage {m['coverage']:.2%}"
                )
        elif line.startswith("/"):
            print("+ /rules · /scores · /quit · * skips one word")
            print(
                "+ Try any prefix of the following text, including the period before Moments."
            )
            print(
                "+ The quick brown fox jumped over the lazy dog. Moments later the animal above was the fox."
            )
            print("+ Change jumped over to ducked under or above to below.")
        else:
            inspect(index, line)


if __name__ == "__main__":
    chat()
