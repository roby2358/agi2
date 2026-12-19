from graphs import *
from collections import defaultdict


def run(train, dev, mode):
    rows = transform(train, mode)
    counts = support(rows, 2)
    rules = {k for k, c in counts.items() if c >= 5}
    hits = stories = total = 0
    for row in transform(dev).values():
        found = sum(k in rules for _, k in windows(row, 2))
        hits += found
        stories += bool(found)
        total += max(0, len(row) - 1)
    examples = defaultdict(list)
    for i, row in rows.items():
        for j, k in windows(row, 2):
            if k in rules and k[0][2] and k[0][2] == k[1][0] and k[1][-1]:
                if not any(x[0] == i for x in examples[k]):
                    examples[k].append((i, row[j : j + 2]))
    return dict(
        stories=len(rows),
        events=sum(map(len, rows.values())),
        distinct=len(counts),
        rules=len(rules),
        hits=hits,
        total=total,
        covered=stories,
        dev=len(dev),
        handoffs=[
            (k, len(examples[k]), examples[k][:3])
            for k in sorted(examples, key=lambda k: (-counts[k], k))[:3]
        ],
    )


if __name__ == "__main__":
    train, dev, _ = split()
    result = {mode: run(train, dev, mode) for mode in controls}
    Path(__file__).with_name("results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result["original"])
