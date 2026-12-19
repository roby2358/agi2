"""A fixed-width symbolic cost model for a stream of extracted events."""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ex51.graphs import controls, key, split, transform
from ex52.join import levels


def shape(row):
    verbs = {}
    return tuple((s, verbs.setdefault(v, len(verbs)), o, b) for s, v, o, b in key(row))


def gain(k):
    roles = {r for s, v, o, b in k for r in (s, o) if r}
    verbs = {v for s, v, o, b in k if isinstance(v, int)}
    # Replace n tagged literals by a rule ID, leading boundary and bindings.
    return 5 * len(k) - 2 - len(roles) - len(verbs)


def fit(rows, encode):
    return [
        {k: c for k, c in counts.items() if c * gain(k) > 4 * len(k) + 1}
        for counts, _ in levels(rows, encode=encode)
    ]


def savings(rows, rules, encode):
    values = {k: gain(k) for group in rules for k in group}
    saved = [0] * len(rules)
    for row in rows.values():
        matches = [[] for _ in row]
        for index, group in enumerate(rules):
            n = index + 2
            best = [0]
            for end, options in enumerate(matches, 1):
                if end >= n:
                    k = encode(row[end - n : end])
                    if k in group:
                        options.append((end - n, values[k]))
                best.append(
                    max([best[-1]] + [best[start] + value for start, value in options])
                )
            saved[index] += best[-1]
    return saved


def run(train, dev, encode):
    rules = fit(train, encode)
    halves = [fit(dict(list(train.items())[i::2]), encode) for i in range(2)]
    a, b = ({k for group in half for k in group} for half in halves)
    cost = 0
    metrics = []
    for i, (group, t, d) in enumerate(
        zip(rules, savings(train, rules, encode), savings(dev, rules, encode)), 2
    ):
        cost += len(group) * (4 * i + 1)
        metrics.append(
            dict(
                length=i,
                types=len(group),
                net_train=t - cost,
                dev_saved=d,
                both_halves=len(group.keys() & a & b),
            )
        )
    return dict(half_intersection=len(a & b), half_union=len(a | b), levels=metrics)


if __name__ == "__main__":
    train, dev, _ = split()
    results = {}
    for mode in controls:
        for encode in (key, shape):
            name = mode + "_" + encode.__name__
            r = run(transform(train, mode), transform(dev), encode)
            results[name] = r
            print(
                name,
                r["half_intersection"],
                r["half_union"],
                [list(x.values())[1:4] for x in r["levels"]],
            )
    Path(__file__).with_name("results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
