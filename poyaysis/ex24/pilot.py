"""CPU sizing probe. Word strings label synthetic nodes and convey no semantics."""

import heapq
import json
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 20


def build(size, rng):
    words = (ROOT / "semantic/resources/training/primer_words.txt").read_text().split()
    rng.shuffle(words)
    assert len(set(words[:size])) == size and size % WIDTH == 0
    spaces = size // WIDTH
    # Four directed predicates per role. Randomly replace destinations in each copy.
    template = [[rng.randrange(WIDTH) for _ in range(4)] for _ in range(WIDTH)]
    signatures, groups, adjacent = {}, [], []
    for i in range(spaces):
        group = words[i * WIDTH : (i + 1) * WIDTH]
        rng.shuffle(group)
        groups.append(group)
        adjacent.append({(i - 1) % spaces, (i + 1) % spaces})
        for name in group:
            signatures[name] = set()
        for name, targets in zip(group, template):
            for verb, dest in enumerate(targets):
                if rng.random() < 0.15:
                    dest = rng.randrange(WIDTH)
                signatures[group[dest]].add(verb)
    for i in range(spaces):
        j = rng.choice(sorted(set(range(spaces)) - adjacent[i] - {i}))
        adjacent[i].add(j)
        adjacent[j].add(i)
    return groups, adjacent, signatures


def search(start, source, groups, adjacent, signatures):
    # Best-first expansion. Return three distinct endpoints per reached space.
    queue = [(-1.0, start, source, (start,))]
    winners = {}
    comparisons = 0
    while queue:
        negative, i, name, path = heapq.heappop(queue)
        seen = winners.setdefault(i, {})
        if name in seen or len(seen) >= 3:
            continue
        seen[name] = -negative
        if len(path) == 4:
            continue
        a = signatures[name]
        for j in adjacent[i]:
            if j in path:
                continue
            for other in groups[j]:
                comparisons += 1
                b = signatures[other]
                score = len(a & b) / max(1, len(a | b))
                if score:
                    heapq.heappush(queue, (negative * score, j, other, path + (j,)))
    return len(winners) - 1, comparisons


def probe(size):
    rng = random.Random(24)
    groups, adjacent, signatures = build(size, rng)
    cases = [(i, rng.choice(groups[i])) for i in rng.choices(range(len(groups)), k=100)]

    def run(pair):
        return search(*pair, groups, adjacent, signatures)

    run(cases[0])
    times, coverage, work = [], [], []
    for case in cases:
        begin = time.perf_counter_ns()
        reached, compared = run(case)
        times.append((time.perf_counter_ns() - begin) / 1e6)
        coverage.append(reached)
        work.append(compared)
    # Measure memory separately so tracing overhead does not affect latency.
    tracemalloc.start()
    graph = build(size, random.Random(24))
    for pair in cases:
        search(*pair, *graph)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dict(
        words=size,
        spaces=len(groups),
        edges=size * 4,
        links=sum(map(len, adjacent)) // 2,
        queries=len(cases),
        median_ms=statistics.median(times),
        p95_ms=sorted(times)[94],
        mean_spaces_reached=statistics.mean(coverage),
        mean_comparisons=statistics.mean(work),
        peak_traced_bytes=peak,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "runs": [probe(n) for n in (1000, 3000)],
            },
            indent=2,
        )
    )
