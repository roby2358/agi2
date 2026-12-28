#!/usr/bin/env -S uv run --locked python
"""Compare forecasts or probe a pair of alternatives after the same call."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
import numpy as np
from ensemble import ARTIFACT, predictions


def main():
    if not ARTIFACT.exists():
        sys.exit("Run just cc-run in ex106q first.")
    with np.load(ARTIFACT) as f:
        model = dict(f)
    terms = model["terms"]
    ids = {w: i for i, w in enumerate(terms)}
    modes = ("aligned4", "aligned16", "mixed16", "routed16", "routed8")
    print("+ Enter a prompt, or prompt | word word · /help")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not line:
            continue
        if line == "/exit":
            break
        prefix, sep, probe = line.partition("|")
        words = prefix.split()
        labels = probe.split()
        if (
            line.startswith("/")
            or not words
            or (sep and (len(labels) != 2 or any(not ids.get(w) for w in labels)))
        ):
            print(
                "+ Enter words without punctuation. Add | and two known alternatives to see their full vocabulary probabilities. /exit"
            )
            continue
        x = np.array([[ids.get(w, 0) for w in words[-24:]]])
        if 0 in x:
            print("+ Unknown words mapped to <unk>.")
        if len(words) > 24:
            print("+ Using the last 24 words.")
        for name, p in predictions(model, x, True):
            if name not in modes:
                continue
            if sep:
                print(f"+ {name:10}", *(f"{w} {p[0, ids[w]]:.5%}" for w in labels))
            else:
                print(f"+ {name:10}", *terms[np.argsort(-p[0])[:8]])


if __name__ == "__main__":
    main()
