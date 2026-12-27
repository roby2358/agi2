"""Route from a supplied start to a supplied end through observed BPE pairs."""

import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from corpus import NL, SPECIAL, V, decode, encode, split
from lexical import tokenizer

STEPS = 8


def graph(tok, train):
    counts = np.zeros((V, V), dtype=np.int32)
    for poem in train:
        ids = np.array(encode(tok, poem)[1:])
        np.add.at(counts, (ids[:-1], ids[1:]), 1)
    counts[NL, :] = counts[:, NL] = 0
    return counts


def wave(edges, goal, steps):
    reachable = np.zeros((steps + 1, edges.shape[0]), dtype=bool)
    reachable[0, goal] = True
    for k in range(1, steps + 1):
        reachable[k] = edges @ reachable[k - 1]
    return reachable


def route(counts, start, goal, steps, reachable=None):
    path = [start]
    for remaining in reversed(range(steps)):
        row = counts[path[-1]]
        if reachable is not None:
            row = row * reachable[remaining]
        elif remaining == 0 and row[goal]:
            row = row * (np.arange(len(row)) == goal)
        best = int(row.argmax())
        if not row[best]:
            break
        path.append(best)
    return path


def examples(tok, held):
    for poem in held:
        for line in poem.splitlines():
            ids = encode(tok, line)[1 : STEPS + 2]
            if len(ids) == STEPS + 1 and min(ids[0], ids[-1]) > len(SPECIAL):
                yield ids
                break


def measure(paths, targets):
    return dict(
        arrivals=sum(
            len(p) == len(t) and p[-1] == t[-1] for p, t in zip(paths, targets)
        ),
        interior_hits=sum(
            a == b for p, t in zip(paths, targets) for a, b in zip(p[1:], t[1:-1])
        ),
        repeated_trigrams=sum(
            len(set(zip(p, p[1:], p[2:]))) < len(p) - 2 for p in paths
        ),
        exact_lines=sum(p == t for p, t in zip(paths, targets)),
        distinct_interiors=len({tuple(p[1:-1]) for p in paths}),
    )


def main():
    tok = tokenizer()
    train, held = split()
    counts = graph(tok, train)
    edges = csr_matrix(counts > 0)
    targets = list(examples(tok, held))
    assert targets
    greedy, guided = [], []
    for ids in targets:
        start, goal = ids[0], ids[-1]
        reach = wave(edges, goal, STEPS)
        greedy.append(route(counts, start, goal, STEPS))
        guided.append(route(counts, start, goal, STEPS, reach))
        assert reach[STEPS, start] == (
            len(guided[-1]) == len(ids) and guided[-1][-1] == goal
        )
    report = dict(
        edges=edges.nnz,
        lines=len(targets),
        interior_slots=(STEPS - 1) * len(targets),
        reference=measure(targets, targets),
        greedy=measure(greedy, targets),
        guided=measure(guided, targets),
    )
    print(report)
    report["examples"] = [
        dict(reference=decode(tok, t), greedy=decode(tok, g), guided=decode(tok, h))
        for t, g, h in zip(targets, greedy, guided)
    ]
    Path(__file__).with_name("results.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
