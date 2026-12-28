"""Paired measurements with the same deployed operations."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split, words
from experiments.analogy.study import Study, probes
from model import WINDOW

from .parts import BUILD

ROOT = BUILD.parent


def evaluate(bank, held, shared):
    study = Study(bank)
    model = study.model
    totals = np.zeros((3, 4))
    known = 0
    for row, ids in zip(held, encode(held, model.terms), strict=True):
        for i in range(1, len(row)):
            y = ids[i]
            known += int(y != 0)
            if row[i] not in shared:
                continue
            x = ids[max(0, i - WINDOW) : i]
            p = model.predict(x)
            totals[[0, 1 if y in x else 2]] += [
                1,
                -np.log2(p[y]),
                p.argmax() == y,
                (p > p[y]).sum() < 32,
            ]
    metrics = {"known": known, "exchange": probes(study, [0])[0]}
    for name, (n, loss, top, access) in zip(("all", "repeat", "new"), totals):
        metrics[name] = {
            "n": int(n),
            "bits": loss / n,
            "top1": top / n,
            "top32": access / n,
        }
    geometry = {}
    for line in (ROOT.parent / "analogy" / "probes.txt").read_text().splitlines():
        a, b, c, d, q, r, u, v = [model.index[w] for w in line.split()]
        m = study.related
        geometry[line] = [
            m[q, a] - m[q, c],
            m[r, c] - m[r, a],
            m[b, u] - m[b, v],
            m[d, v] - m[d, u],
        ]
    metrics["positive_margins"] = int((np.array(list(geometry.values())) > 0).sum())
    metrics["margins"] = geometry
    return metrics


def compare(path):
    _, held = split(path)
    banks = {}
    for name, file in [("original", MODEL), ("grounded", BUILD / "weights.npz")]:
        with np.load(file) as data:
            banks[name] = dict(data)
    assert banks["original"]["digest"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (
        banks["grounded"]["digest"]
        == hashlib.sha256(
            path.read_bytes() + (BUILD / "grounding.txt").read_bytes()
        ).hexdigest()
    )
    shared = set.intersection(*(set(bank["terms"]) for bank in banks.values()))
    results = {}
    lines = ["# Paired generations, seed 97, 32 words"]
    for name, bank in banks.items():
        results[name] = evaluate(bank, held, shared)
        print(name, {k: v for k, v in results[name].items() if k != "margins"})
    from model import Model

    models = {name: Model(bank) for name, bank in banks.items()}
    for prompt in (
        "i remember the sea",
        "i hear the birds",
        "the night is still",
        "o captain my captain",
        "the stormy sea was",
        "i felt happy in the",
    ):
        for name, model in models.items():
            lines.append(f"**{name}** {prompt} {model.generate(words(prompt), 32, 97)}")
    (ROOT / "samples.md").write_text("\n\n".join(lines) + "\n")
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
