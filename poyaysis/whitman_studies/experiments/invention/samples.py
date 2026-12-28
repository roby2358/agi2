"""Paired draws with the same rank uniforms and the REPL sampling policy."""

import sys
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split, words
from model import WINDOW

from .study import ROOT, Trial


def generate(trial, prompt, index):
    ids = [trial.model.index.get(w, 0) for w in words(prompt)]
    rng = np.random.default_rng(97)
    for _ in range(32):
        x = np.asarray(ids[-WINDOW:])
        p = list(trial.predictions(x))[index].copy()
        p[ids[-8:]] *= 0.5
        top = np.argsort(-p, kind="stable")[:32]
        ids.append(rng.choice(top, p=p[top] / p[top].sum()))
    return " ".join(trial.model.terms[ids])


def samples(path):
    with np.load(MODEL) as data:
        bank = dict(data)
    train, held = split(path)
    trial = Trial(bank, encode(train[len(held) :], bank["terms"]))
    lines = ["# Seed 97, 32 generated words per prompt"]
    for prompt in (
        "i remember the sea",
        "i hear the birds",
        "the night is still",
        "o captain my captain",
    ):
        for i in [0, 10]:
            lines.append(f"**{i}** {generate(trial, prompt, i)}")
    (ROOT / "samples.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    samples(Path(sys.argv[1]))
