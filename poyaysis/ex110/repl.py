#!/usr/bin/env -S uv run --locked --project ../../../whitman python
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "whitman"))
from compiler import words
from study import generate, model, terms, word_map


def main():
    m = word_map()
    print("+ Enter a passage. Steering starts after 20 words. /exit to finish.")
    while True:
        try:
            line = input("> ")
        except EOFError:
            return
        if line.strip() == "/exit":
            return
        ids = [model.index.get(w, 0) for w in words(line)]
        if ids:
            for label, scale in [("Whitman", 0), ("Rolling", 0.2)]:
                print("+", label, " ".join(terms[generate(ids, m, scale, 97)]))


if __name__ == "__main__":
    main()
