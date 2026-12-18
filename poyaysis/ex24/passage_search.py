"""Recover answer slots by analogy with other passages sharing a noun."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from language_trial import extract, training


def signatures(edges, q, two):
    slots = defaultdict(set)
    for a, r, b in edges:
        slots[a].add(("out", r))
        slots[b].add(("in", r))
    slots[q[1]].add(("asked", q[0]))
    if two:
        # Carry the question marker across its adjacent edges once.
        for a, r, b in edges:
            if a == q[1]:
                slots[b].add(("from_query", r))
            if b == q[1]:
                slots[a].add(("to_query", r))
    return slots


def trial(two):
    entries = []
    index = defaultdict(set)
    for line in (training / "primer.txt").read_text().splitlines():
        context, _, gold = line.partition("?")
        parsed = extract(context)
        if not parsed:
            continue
        k, edges, q = parsed
        nodes = signatures(edges, q, two)
        for n in nodes:
            index[n].add(len(entries))
        entries.append((k, nodes, gold.split(".")[0].strip().lower().split()[1]))
    counts = defaultdict(Counter)
    traces = {}
    # Restrict examples to the first half. A donor cannot give away the answer word.
    split = len(entries) // 2
    for i, (k, nodes, gold) in enumerate(entries[split:], split):
        # Exclude the donor's own answer as a bridge. Never use the target gold for retrieval.
        candidates = set.union(*(index[n] for n in nodes))
        options = []
        for j in sorted(candidates):
            if j >= split:
                continue
            _, other, answer = entries[j]
            if answer in nodes:
                continue
            a, b = (
                set(map(frozenset, nodes.values())),
                set(map(frozenset, other.values())),
            )
            options.append((len(a & b) / len(a | b), -j))
        counts[k]["queries"] += 1
        if not options:
            counts[k]["abstain"] += 1
            continue
        confidence, negative = max(options)
        _, example, y = entries[-negative]
        transfer = [x for x in nodes if nodes[x] == example[y]]
        counts[k]["correct"] += int(transfer == [gold])
        counts[k]["ambiguous"] += int(len(transfer) > 1)
        counts[k]["no_match"] += int(not transfer)
        traces.setdefault(
            k,
            dict(
                query=i,
                source=-negative,
                answer=y,
                transfer=transfer,
                expected=gold,
                similarity=confidence,
            ),
        )
    print(counts)
    return dict(counts=counts, traces=traces)


def run():
    report = {"local": trial(False), "neighbor": trial(True)}
    Path("results/passages.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
