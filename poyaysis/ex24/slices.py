"""Exact dynamic programming over simple paths on induced slices of the large worlds."""

import json
from collections import deque
from pathlib import Path

from landscape import Search, collect, make


def shortest(s, donor):
    queue = deque([(0,)])
    seen = {0}
    while queue:
        path = queue.popleft()
        if path[-1] == s.home[donor]:
            return path
        for i in s.adj[path[-1]]:
            if i not in seen:
                queue.append(path + (i,))
                seen.add(i)
    raise AssertionError("Unexpected isolated role")


def exact(s):
    # Dominance only for states with identical current role AND visited worlds.
    layer = {(s.query, frozenset([0])): 1.0}
    best = {}
    for depth in range(6):
        following = {}
        for (x, visited), score in layer.items():
            for j in s.adj[s.home[x]]:
                if j in visited:
                    continue
                mask = visited | {j}
                for weight, y in s.step(x, j):
                    value = score * weight
                    if value > following.get((y, mask), 0):
                        following[y, mask] = value
                    if value > best.get(y, 0):
                        best[y] = value
        layer = following
    return {"endpoints": {n: [(v, (n,))] for n, v in best.items()}}


def check():
    results = []
    for size in (1000, 3000):
        for seed in range(30):
            s, cases = make(size, seed)
            for c in cases[:4]:
                keep = set()
                for name in c["valid"]:
                    keep.update(shortest(s, name))
                for i in list(s.adj[0]) + [s.home[n] for n in c["facts"]]:
                    if len(keep) < 8:
                        keep.add(i)
                sub = Search(
                    s.groups,
                    [
                        {j: w for j, w in a.items() if j in keep and i in keep}
                        for i, a in enumerate(s.adj)
                    ],
                    s.duties,
                    s.query,
                )

                def hit(r):
                    return sorted(
                        {x[1] for x in collect(r, c["facts"])[:3]} & set(c["truth"])
                    )

                gold = hit(exact(sub))
                predicted = hit(sub.routes())
                # Direct control compares each candidate with the source regardless of linkage.
                direct = sorted(
                    [
                        (len(s.duties[s.query] & s.duties[x]), act)
                        for x, act in c["facts"].items()
                    ],
                    reverse=True,
                )
                directset = sorted(a for n, a in direct if n == direct[0][0])
                results.append(
                    dict(
                        size=size,
                        seed=seed,
                        case=c["kind"],
                        worlds=sorted(keep),
                        reference=gold,
                        bounded=predicted,
                        wide=hit(sub.routes(beam=6)),
                        full=hit(sub.routes(beam=20)),
                        direct=directset == sorted(c["truth"]),
                    )
                )
        r = [v for v in results if v["size"] == size]
        print(
            size,
            sum(len(set(v["bounded"]) & set(v["reference"])) for v in r),
            sum(len(v["reference"]) for v in r),
            sum(v["direct"] for v in r),
            [
                sum(len(set(v[k]) & set(v["reference"])) for v in r)
                for k in ("wide", "full")
            ],
        )
    Path("results/slices.json").write_text(json.dumps(results) + "\n")


if __name__ == "__main__":
    check()
