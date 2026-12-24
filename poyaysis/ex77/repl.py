#!/usr/bin/env python3
"""Show the decompiled predictor's next-character distribution."""

import json
import math
import os
from pathlib import Path
import struct
import subprocess

os.chdir(Path(__file__).resolve().parent)
vocab = json.loads(Path("../ex76/config.json").read_text())["vocab"]
codes = {c: i for i, c in enumerate(vocab)}


def predict(text):
    ids = []
    for ch in text:
        if len(ids) == 128:
            ids = ids[-64:]
        ids.append(codes.get(ch, 1))
    request = struct.pack(f"<B{len(ids)}H", len(ids), *ids)
    data = subprocess.check_output(["build/logic"], input=request)
    return struct.unpack("<384d", data[-384 * 8 :])


def main():
    print("+ Enter a prompt starting with ~. Type /quit to exit.")
    while True:
        try:
            prompt = input("> ")
        except EOFError:
            break
        if prompt == "/quit":
            break
        if not prompt:
            continue
        logp = predict(prompt)
        top = sorted(range(384), key=logp.__getitem__, reverse=True)[:5]
        print("+", "  ".join(f"{vocab[i]!r} {math.exp(logp[i]):.2%}" for i in top))


if __name__ == "__main__":
    main()
