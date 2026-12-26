#!/usr/bin/env -S uv run --locked python
"""Run the procedural predictor without loading the C simulator or PyTorch."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from constants import Constants, T
from procedure import Poem, shares


def inspect(book, ledger):
    context = ledger.proposal + ledger.correction
    stages = [
        shares(ledger.proposal),
        shares(context),
        shares(context + ledger.topic),
        ledger.probabilities(),
    ]
    print("+ Copy uses", "learned fallback" if ledger.fallback else "25 history rules")
    print("+ Char   proposal    context      topic       copy included")
    choices = list(
        dict.fromkeys([p.argmax() for p in stages] + list(np.argsort(-stages[-1])[:5]))
    )
    for i in choices:
        print(f"+ {book.vocab[i]!r:5}", *(f"{p[i]:10.3%}" for p in stages))


def respond(book, text):
    generate = text.startswith("/poem ")
    if generate:
        text = text[6:].strip()
    if not text.startswith("~"):
        text = "~" + text
    if len(text) > T or set(text) - book.ids.keys():
        print("+ Use up to 128 known characters including ~. Try 今夜的月")
        return
    poem = Poem(book)
    for c in text:
        ledger = poem.append(book.ids[c])
    if not generate:
        inspect(book, ledger)
        return
    rng = np.random.default_rng(804)
    for _ in range(min(64, T - len(text))):
        p = ledger.probabilities()
        p[1] = 0
        token = rng.choice(len(p), p=shares(np.log(np.maximum(p, 1e-300)) / 0.85))
        text += book.vocab[token]
        ledger = poem.append(token)
    print(text)


def main():
    book = Constants()
    print(
        "+ Enter a prompt for candidate scores, /poem PROMPT for a seeded sample, /quit to exit."
    )
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text == "/quit":
            break
        if text == "/help":
            print("+ Try 今夜的月 or /poem 春風. Each prompt starts a new history.")
        elif text:
            respond(book, text)


if __name__ == "__main__":
    main()
