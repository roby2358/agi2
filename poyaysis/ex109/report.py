"""Paired poem bootstrap for the preselected model versus its parent."""

import json
import sys
from pathlib import Path

import numpy as np

from compiler import encode, words
from model import Model, cases

from .data import BUILD, ROOT, load


def report(path):
    bank, _, held = load(path)
    with np.load(BUILD / "10.npz") as selected:
        assert selected["digest"] == bank["digest"]
        models = [Model(bank), Model(selected)]
    totals = []
    for row in encode(held, bank["terms"]):
        delta = np.zeros(4)
        for x, y in cases([row]):
            p, q = [model.predict(x) for model in models]
            delta[:2] += [1, np.log2(p[y] / q[y])]
            if y not in x:
                seen = np.unique(x)
                delta[2:] += [
                    1,
                    np.log2(p[y] / q[y])
                    + np.log2((1 - q[seen].sum()) / (1 - p[seen].sum())),
                ]
        totals.append(delta)
    t = np.array(totals)
    rng = np.random.default_rng(97)
    sample = t[rng.integers(len(t), size=(10000, len(t)))].sum(1)
    intervals = np.percentile(sample[:, 1::2] / sample[:, ::2], [2.5, 97.5], axis=0)
    print(intervals)
    (ROOT / "paired.json").write_text(
        json.dumps({"intervals": intervals.tolist(), "by_poem": t.tolist()}, indent=2)
        + "\n"
    )
    lines = ["# Same prompts, seed 97, 32 new positions"]
    for prompt in (
        "i remember the sea",
        "i hear the birds",
        "the night is still",
        "o captain my captain",
    ):
        for name, model in zip(("original", "trial 10"), models, strict=True):
            lines.append(f"**{name}** {prompt} {model.generate(words(prompt), 32, 97)}")
    (ROOT / "samples.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
