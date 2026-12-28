"""Score known next words after the same prefixes in each condition."""

import hashlib
import sys
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split
from model import ROUTED, Model, cases, combine


def evaluate(path):
    with np.load(MODEL) as bank:
        if bank["digest"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Corpus changed. Run just build again.")
        model = Model(bank)
    _, held = split(path)
    rows = encode(held, model.terms)
    variants = {
        "forecast": np.zeros(5),
        "fixed pointer": ROUTED * [1, 0, 0, 0, 0],
        "no follow": ROUTED * [1, 1, 0, 1, 0],
        "fixed routed": ROUTED,
        "calibrated": model.calibrated,
    }
    labels = [*variants, "invention"]
    totals = np.zeros((3, len(labels), 3))
    n = np.zeros(3, dtype=int)
    for prefix, target in cases(rows):
        base, reads = model.inspect(prefix)
        groups = [0, 1 if target in prefix else 2]
        n[groups] += 1
        predictions = [combine(base, reads, w) for w in variants.values()]
        predictions.append(model.predict(prefix))
        for i, p in enumerate(predictions):
            totals[groups, i] += [
                -np.log2(p[target]),
                p.argmax() == target,
                (p > p[target]).sum() < 32,
            ]
    print(n[0], "known targets of", sum(len(row) - 1 for row in rows))
    for group, count, table in zip(("All", "Repeated", "New to window"), n, totals):
        print(group, count)
        print("condition       bits    top1   top32")
        for label, measures in zip(labels, table / count):
            print(f"{label:14} {measures[0]:.4f} {measures[1]:7.2%} {measures[2]:7.2%}")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
