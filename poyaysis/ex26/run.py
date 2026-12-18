"""Benchmark independent queries on fresh seeds. No weights are trained."""

from pathlib import Path
import sys, json, time, heapq, statistics
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex24"))
from landscape import make, Search, collect, decide
from slices import shortest, exact


def visited(s, limit=6):
    # One budget per world, with incomparable histories allowed for a role.
    q = [(-1.0, 0, (s.query,), 1)]
    paths = defaultdict(list)
    count = defaultdict(int)
    masks = defaultdict(list)
    while q:
        val, depth, p, mask = heapq.heappop(q)
        name = p[-1]
        i = s.home[name]
        if any(old & mask == old for old in masks[name]):
            continue
        if count[i] >= limit:
            continue
        masks[name].append(mask)
        count[i] += 1
        if depth:
            paths[name].append((-val, p))
        if depth == 6:
            continue
        for j in s.adj[i]:
            if mask >> j & 1:
                continue
            for w, y in s.step(name, j):
                heapq.heappush(q, (val * w, depth + 1, p + (y,), mask | 1 << j))
    return dict(endpoints=paths)


def subgraph(s, c):
    keep = set()
    for d in c["valid"]:
        keep.update(shortest(s, d))
    for j in list(s.adj[0]) + [s.home[n] for n in c["facts"]]:
        if len(keep) < 8:
            keep.add(j)
    return Search(
        s.groups,
        [
            {j: w for j, w in a.items() if j in keep and i in keep}
            for i, a in enumerate(s.adj)
        ],
        s.duties,
        s.query,
    )


policies = {
    "three": lambda s: s.routes(),
    "six": lambda s: s.routes(beam=6),
    "ten": lambda s: s.routes(beam=10),
    "visited": visited,
}


def direct(s, c):
    # Direct comparison assumes a globally aligned predicate dictionary.
    share = s.duties[s.query]
    matches = {x: len(s.duties[x] & share) for x in c["facts"]}
    return sorted(x for x in c["facts"] if matches[x] == max(matches.values()))


def run():
    raw = []
    for overlap in (1.0, 0.65):
        for seed in range(100, 130):
            s, cases = make(3000, seed, overlap=overlap)
            cases = cases[:4]
            slices = [subgraph(s, c) for c in cases]

            def hits(r, c):
                return sorted(
                    {row[1] for row in collect(r, c["facts"])[:3]} & set(c["truth"])
                )

            refs = [hits(exact(sub), c) for sub, c in zip(slices, cases)]
            d = sum(
                {c["facts"][x] for x in direct(s, c)} == set(c["truth"]) for c in cases
            )
            for key, fn in policies.items():
                s.cache.clear()
                start = time.perf_counter()
                routes = fn(s)
                rankings = [collect(routes, c["facts"]) for c in cases]
                ms = 1000 * (time.perf_counter() - start)
                valid = [hits(fn(sub), c) for sub, c in zip(slices, cases)]
                missed = [
                    (c["kind"], sorted(set(ref) - set(kept)))
                    for c, ref, kept in zip(cases, refs, valid)
                    if set(ref) - set(kept)
                ]
                row = dict(
                    overlap=overlap,
                    seed=seed,
                    policy=key,
                    ms=round(ms, 3),
                    direct=d,
                    reached=len(routes["endpoints"]),
                    reference=sum(map(len, refs)),
                    lost=missed,
                    exact=sum(
                        set(decide(r)) == set(c["truth"])
                        for r, c in zip(rankings, cases)
                    ),
                )
                raw.append(row)
                if seed == 100 and key == "ten":
                    # Store a compiled sparse max-product selector over endpoint IDs.
                    selector = {k: max(v)[0] for k, v in routes["endpoints"].items()}
                    Path(f"selector{overlap}.json").write_text(
                        json.dumps(
                            dict(
                                weights=selector,
                                checks=[
                                    dict(facts=c["facts"], answer=decide(r))
                                    for c, r in zip(cases, rankings)
                                ],
                            )
                        )
                        + "\n"
                    )
        for k in policies:
            rows = [r for r in raw if r["overlap"] == overlap and r["policy"] == k]
            total = sum(r["reference"] for r in rows)
            lost = sum(len(xs) for r in rows for _, xs in r["lost"])
            print(
                overlap,
                k,
                total - lost,
                total,
                sum(r["exact"] for r in rows),
                sum(r["direct"] for r in rows),
                sorted(r["ms"] for r in rows)[28],
                round(statistics.mean(r["reached"] for r in rows)),
                flush=True,
            )
    Path("results.json").write_text(json.dumps(raw) + "\n")


if __name__ == "__main__":
    run()
