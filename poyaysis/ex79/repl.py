#!/usr/bin/env python3
"""Side-by-side predictions from Daughter and the rule program."""

import json
import math
import os
from pathlib import Path
import struct
import subprocess

os.chdir(Path(__file__).resolve().parent)
vocab = json.loads(Path("../ex76/config.json").read_text())["vocab"]
codes = {c: i for i, c in enumerate(vocab)}


def show(label, p):
    best = sorted(range(384), key=p.__getitem__, reverse=True)[:4]
    print("+", label, " ".join(f"{vocab[i]!r} {p[i]:.2%}" for i in best))


def predict(text):
    ids = []
    for ch in text:
        if len(ids) == 128:
            ids = ids[-64:]
        ids.append(codes.get(ch, 1))
    request = struct.pack(f"<B{len(ids)}H", len(ids), *ids)
    data = subprocess.check_output(["build/replay"], input=request)
    q = struct.unpack("<384d", data[-3072:])
    source = subprocess.check_output(["../ex76/build/daughter", "--check", text])
    p = [math.exp(y) for y in struct.unpack("<384d", source[-3072:])]
    show("Original", p)
    show("Rules   ", q)
    data = subprocess.check_output(["build/replay", "--hard"], input=request)
    hard = struct.unpack("<384d", data[-3072:])
    show("Hard    ", hard)
    print(
        f"+ Rules TV {sum(abs(a - b) for a, b in zip(p, q)) / 2:.2%} · Hard TV {sum(abs(a - b) for a, b in zip(p, hard)) / 2:.2%}"
    )


if __name__ == "__main__":
    print("+ Enter a prompt starting with ~ or /quit.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text == "/quit":
            break
        if text:
            predict(text)
