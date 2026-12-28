#!/usr/bin/env -S uv run --locked python
"""Explore the compiled head without the training corpus."""

from pathlib import Path
import sys
import numpy as np
from semantic import logits, stream


def main():
    path = Path(__file__).with_name("head.npz")
    if not path.exists():
        sys.exit("Run just cc-run in ex106 first.")
    with np.load(path) as model:
        terms = model["terms"]
        score = logits(model["e"], model["wq"], model["wk"])
    ids = {w: i for i, w in enumerate(terms)}
    seed = 106
    print("+ Enter content words or /help.")
    for line in sys.stdin:
        text = line.lower().strip()
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/help":
            print(
                "+ Try ocean storm. /seed N changes sampling. /vocabulary lists words. /exit stops."
            )
            continue
        if text == "/vocabulary":
            print("+", " ".join(sorted(ids)))
            continue
        if text.startswith("/seed"):
            parts = text.split()
            if len(parts) == 2 and parts[1].isdecimal():
                seed = int(parts[1])
            print("+ Seed", seed)
            continue
        missing = [w for w in text.split() if w not in ids]
        if missing:
            print("+ Outside content vocabulary:", *missing)
            continue
        prompt = [ids[w] for w in text.split()]
        if len(terms) - len(set(prompt)) < 12:
            print("+ Leave room for twelve new words.")
            continue
        print("+", " ".join(terms[stream(score, prompt, 12, seed)]))


if __name__ == "__main__":
    main()
