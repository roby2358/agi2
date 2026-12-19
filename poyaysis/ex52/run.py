from join import children, levels
from ex51.graphs import controls, transform, split, support, windows
from collections import Counter
from pathlib import Path
import json


def run(data, dev, mode):
    rows = transform(data, mode)
    it = levels(rows)
    pairs, _ = next(it)
    triples, locations = next(it)
    assert triples == {k: c for k, c in support(rows, 3).items() if c >= 5}
    assert all(a in pairs and b in pairs for a, b in map(children, triples))
    loose = set(map(children, triples))
    tally = Counter()
    for row in dev.values():
        for _, k in windows(row, 3):
            tally["total"] += 1
            a, b = children(k)
            tally["both_pairs"] += a in pairs and b in pairs
            tally["joined"] += (a, b) in loose
            tally["bound"] += k in triples
    ranked = sorted(triples, key=lambda k: (-triples[k], k))
    example = next(
        (
            k
            for k in ranked
            if len({e[1] for e in k}) == 3 and k[0][0] == k[2][0] != k[1][0]
        ),
        ranked[0],
    )
    witnesses = [
        (i, rows[i][j : j + 3])
        for i, hits in locations.items()
        for j, k in hits.items()
        if k == example
    ]
    return dict(
        types=len(triples),
        **tally,
        example=example,
        support=triples[example],
        witnesses=witnesses[:3],
    )


if __name__ == "__main__":
    train, dev, _ = split()
    results = {m: run(train, transform(dev), m) for m in controls}
    Path(__file__).with_name("results.json").write_text(json.dumps(results) + "\n")
    for m, r in results.items():
        print(m, list(r.values())[:5])
    print(results["original"])
