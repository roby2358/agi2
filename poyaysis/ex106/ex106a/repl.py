#!/usr/bin/env -S uv run --locked python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from views import ROOT, model, cosine, geometry, standardized, mixed
from semantic import logits, stream


def main():
    terms, e, q, k = model()
    ids = {str(w): i for i, w in enumerate(terms)}
    with np.load(ROOT / "ordered.npz") as f:
        b = f["b"]
    base = logits(e, q, k)
    anchor = standardized(base)
    directed = standardized(e @ b @ e.T)
    print("+ Enter content words, /views WORD, /help or /exit.")
    while True:
        try:
            text = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/help":
            print(
                "+ Try ocean storm, then storm ocean. /views bird lists neighbors. /vocabulary lists words."
            )
            continue
        if text == "/vocabulary":
            print("+", " ".join(sorted(ids)))
            continue
        parts = text.split()
        if parts[0] == "/views":
            if len(parts) != 2 or parts[1] not in ids:
                print("+ Use /views followed by one known word.")
                continue
            for name, x in [
                ("original", e),
                ("forward", e @ geometry(e, b)),
                ("backward", e @ geometry(e, b.T)),
            ]:
                print("+", name, *terms[np.argsort(-cosine(x)[ids[parts[1]]])[1:9]])
            continue
        if any(w not in ids for w in parts) or len(set(parts)) > len(terms) - 12:
            print("+ Use known content words and leave twelve free. Try /vocabulary.")
            continue
        p = [ids[w] for w in parts]
        print("+ original", *terms[stream(base, p, 12, 106)])
        print("+ ordered ", *terms[mixed(anchor, directed, p, 106)])


if __name__ == "__main__":
    main()
