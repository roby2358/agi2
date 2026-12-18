"""Bounded max-product search over live projections or compiled word neighbors."""

import gzip
import itertools
import json
from collections import defaultdict
from functools import lru_cache
from heapq import heappop, heappush
from pathlib import Path


def routes(start, neighbors, group, stop, hops=5, budget=600, beam=10):
    # The queue stores negative strength, the path and its raw edge scores.
    queue = [(-1.0, (start,), ())]
    result = defaultdict(list)
    expanded = defaultdict(set)
    visits = defaultdict(int)
    while queue:
        neg, path, weights = heappop(queue)
        node = path[-1]
        if weights and len(result[node]) < 3:
            result[node].append((-neg, path, weights))
        if not budget or stop(node) or len(weights) >= hops:
            continue
        space = group(node)
        if visits[node] >= 2 or (
            node not in expanded[space] and len(expanded[space]) >= beam
        ):
            continue
        expanded[space].add(node)
        visits[node] += 1
        budget -= 1
        used = {group(x) for x in path}
        for nxt, score in neighbors(node, used):
            if group(nxt) in used or score <= 0:
                continue
            heappush(
                queue,
                (
                    neg * score * (0.85 if weights else 1),
                    path + (nxt,),
                    weights + (score,),
                ),
            )
    return result


def live(memory, src, role, dst):
    def neighbors(node, used):
        world, name = node
        for other in memory.db:
            if other in used:
                continue
            _, rows = memory.rank(world, name, other)
            for score, x, _ in rows if other == dst else rows[:10]:
                yield (other, x), score

    paths = routes(
        (src, role), neighbors, lambda n: n[0], lambda n: n[0] == dst, budget=160
    )
    return {x: rows for (w, x), rows in paths.items() if w == dst}


def show(paths, describe):
    lines = []
    for score, path, weights in paths:
        text = describe(path[0])
        for link, node in zip(weights, path[1:]):
            text += f" —{link:.3f}→ {describe(node)}"
        lines.append(f"{score:.5g}  {text}")
    return "\n".join(lines)


class Stories:
    def __init__(self):
        with gzip.open(Path(__file__).with_name("stories.json.gz"), "rt") as f:
            data = json.load(f)
        self.words = data["words"]
        self.ids = {x: i for i, x in enumerate(self.words)}
        self.edges = data["edges"]
        self.relations = defaultdict(dict)
        for a, v, b, n in data["rows"]:
            self.relations[a][(v, b)] = n
            self.relations[b][("-" + v, a)] = n
        self.stats = f"{len(self.words):,} words · {len(self.relations):,} with relations · {sum(map(bool, self.edges)):,} with analogy links · {data['stories']:,} stories"

    def evidence(self, word):
        i = self.ids.get(word)
        if i is None:
            return "Outside the story vocabulary."
        lines = []
        for (v, j), n in sorted(
            self.relations.get(i, {}).items(), key=lambda item: -item[1]
        )[:8]:
            a, b = (j, i) if v.startswith("-") else (i, j)
            lines.append(f"{n}  {self.words[a]} {v.lstrip('-')} {self.words[b]}")
        return (
            "Story matches (passage counts only)\n" + "\n".join(lines)
            if lines
            else "No recorded relations."
        )

    def search(self, word, target=None):
        for x in (word, target):
            if x is not None and x not in self.ids:
                raise ValueError(f"Outside the story vocabulary — {x}.")
        start = self.ids[word]
        end = self.ids.get(target)
        if start == end:
            raise ValueError("Choose two different words.")
        found = routes(
            start,
            lambda i, used: self.edges[i],
            lambda i: i,
            lambda i: i == end,
            budget=2500 if target else 180,
        )
        keys = sorted(found, key=lambda i: (-found[i][0][0], self.words[i]))
        if target:
            keys = [end] if end in found else []
        return {self.words[k]: found[k] for k in keys[:10]}

    def explain(self, path):
        notes = []
        for a, b in itertools.pairwise(path):
            x, y = self.relations[a], self.relations[b]
            shared = sorted(x.keys() & y.keys(), key=lambda k: (-min(x[k], y[k]), k))
            clues = []
            for v, j in shared[:3]:
                clue = (
                    f"{self.words[j]} {v[1:]} _"
                    if v.startswith("-")
                    else f"_ {v} {self.words[j]}"
                )
                clues.append(f"{clue} ({x[v, j]}/{y[v, j]})")
            notes.append(f"{self.words[a]} ↔ {self.words[b]} — " + ", ".join(clues))
        return "\n".join(notes)


@lru_cache(maxsize=1)
def stories():
    return Stories()
