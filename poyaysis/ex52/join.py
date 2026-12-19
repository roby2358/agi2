"""Overlap two canonical motifs, preserving bindings across their seam."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ex51.graphs import key
from collections import Counter


def children(rule):
    # key expects sentence indices. Recover them from change flags.
    j = 0
    row = []
    for s, v, o, b in rule:
        j += b
        row.append((s or "", v, o or "", j))
    return key(row[:-1]), key(row[1:])


def extend(rows, prior, n, minimum=5, encode=key):
    counts = Counter()
    out = {}
    for i, hits in prior.items():
        found = {}
        for j in hits:
            if j + 1 in hits:
                found[j] = encode(rows[i][j : j + n])
        counts.update(set(found.values()))
        if found:
            out[i] = found
    rules = {k: c for k, c in counts.items() if c >= minimum}
    return rules, {
        i: {j: k for j, k in hits.items() if k in rules} for i, hits in out.items()
    }


def levels(rows, minimum=5, encode=key):
    prior = {i: dict.fromkeys(range(len(row))) for i, row in rows.items()}
    n = 2
    while True:
        rules, prior = extend(rows, prior, n, minimum, encode)
        if not rules:
            return
        yield rules, prior
        n += 1
