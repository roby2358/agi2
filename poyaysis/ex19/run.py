"""Mine a connected common pattern, then predict additional edges."""

import sys, json, random
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex15"))
from align import search

names = [
    "kingdom king governor province",
    "corporation ceo manager division",
    "hospital director doctor ward",
    "pack alpha beta group",
    "expedition captain coordinator team",
]


def graph(i, extra):
    a, b, c, d = names[i].split()
    return [
        (b, ["rules", "runs", "runs", "leads", "commands"][i], a),
        (c, "administers", d),
        (d, "belongs to", a),
    ] + [(c, v, b) for v in extra]


def align(i, j):
    a, b = graph(i, []), graph(j, [])
    (m,) = search(a, b, {a[0][2]: b[0][2]})
    return m["nodes"]


def project(i, extra):
    nodes = align(i, 4)
    return {(nodes[a], v, nodes[b]) for a, v, b in graph(i, extra)[3:]}


def evaluate(extras, truth):
    donors = [project(i, x) for i, x in enumerate(extras)]
    expected = set(graph(4, truth)[3:])
    counts = Counter(e for d in donors for e in d)

    def scores(d):
        return dict(
            predictions=sorted(d),
            hit=len(d & expected),
            false=len(d - expected),
            miss=len(expected - d),
        )

    # Choose donor by agreement with other donors, before revealing the test truth.
    selected = max(donors, key=lambda d: -sum(len(d ^ x) for x in donors))
    result = {
        str(t): scores({e for e, n in counts.items() if n >= t}) for t in range(1, 5)
    }
    result["selected"] = scores(selected)
    result["oracle"] = scores(min(donors, key=lambda d: len(d ^ expected)))
    return result


common = ["reports", "advises"]
unique = ["crowns", "audits", "treats", "challenges"]
example = evaluate([common + [u] for u in unique], common)
runs = []
for seed in range(100):
    rng = random.Random(seed)
    rates = dict(zip(common + unique, [0.95, 0.8, 0.25, 0.25, 0.15, 0.1]))

    def draw():
        return [v for v, p in rates.items() if rng.random() < p]

    runs.append(evaluate([draw() for i in unique], draw()))
totals = {}
for k in example:
    h, f, m = [sum(r[k][v] for r in runs) for v in ("hit", "false", "miss")]
    totals[k] = dict(
        precision=h / (h + f), recall=h / (h + m), predictions=h + f, errors=f + m
    )
assert example["4"]["false"] == 0 and example["selected"]["false"] == 1
print(totals)
Path("results.json").write_text(
    json.dumps(
        dict(
            domains=names,
            maps=[align(i, 4) for i in range(4)],
            example=example,
            totals=totals,
            runs=runs,
        ),
        sort_keys=True,
    )
    + "\n"
)
