"""Stress only the default search policy beyond the vocabulary list."""

import json
import statistics
from pathlib import Path
from time import perf_counter

from experiment import collect, fit_path, make, score

rows = []
for seed in range(30):
    s, cases = make(10000, seed)
    begin = perf_counter()
    routes = s.routes()
    ranks = collect(routes, cases[2]["facts"])
    for row in ranks[:3]:
        fit_path(s.explain(row[2]))
    rows.append(
        dict(
            seed=seed,
            ms=1000 * (perf_counter() - begin),
            reached=len(routes["endpoints"]),
            scores=[score(collect(routes, c["facts"]), c) for c in cases],
        )
    )
print(
    statistics.median(r["ms"] for r in rows),
    sorted(r["ms"] for r in rows)[28],
    sum(x["exact"] for r in rows for x in r["scores"][:4]),
)
Path("results/stress.json").write_text(json.dumps(rows) + "\n")
