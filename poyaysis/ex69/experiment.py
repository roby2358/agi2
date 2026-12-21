"""Score every held-out prefix, including the role-sensitive noun."""

import json
from collections import Counter, defaultdict
from math import log2
from pathlib import Path

from model import TARGET, Index, build, corpus, held, key, words


def score(counts, w):
    if not counts:
        return 0, 0, 0
    best = max(counts.values())
    # Expected accuracy under uniform tie breaking.
    return (
        int(counts.get(w) == best) / sum(v == best for v in counts.values()),
        counts.get(w, 0) / sum(counts.values()),
        1,
    )


def run():
    train, rules, index = build()
    test = [r for r in corpus() if held(r)]
    assert not set(train) & set(test)
    assert len(train) + len(test) == index.total
    assert [fields for fields, _ in rules] == [(4, 14), (5, 14)]
    assert all(
        row[table[key(row, fields)]] == row[TARGET]
        for fields, table in rules
        for row in test
    )
    seen = Index(train)
    grams = defaultdict(Counter)
    for row in train:
        for i, w in enumerate(row):
            for n in range(min(i, 4) + 1):
                grams[i, row[i - n : i]][w] += 1
    totals = defaultdict(Counter)

    def add(name, counts, w):
        acc, p, c = score(counts, w)
        t = totals[name]
        t.update(n=1, top1=acc, covered=c, miss=int(p == 0), bits=-log2(p) if p else 0)

    for row in test:
        s = index.all
        literal = seen.all
        for i, w in enumerate(row):
            current = index.counts(s, i)
            assert sum(current.values()) == s.bit_count()
            local = next(
                grams[i, row[i - n : i]]
                for n in range(min(4, i), -1, -1)
                if (i, row[i - n : i]) in grams
            )
            add("compiled", current, w)
            add("5gram", local, w)
            if i == TARGET:
                add("compiled noun", current, w)
                add("5gram noun", local, w)
                add("literal noun", seen.counts(literal, i), w)
                add("last animal", {row[8]: 1}, w)
                add("first animal", {row[3]: 1}, w)
                add("unbound animals", {row[3]: 1, row[8]: 1}, w)
                assert current == {w: 1}
                for name, missing in (
                    ("hide verb", {4}),
                    ("hide preposition", {5}),
                    ("hide both", {4, 5}),
                    ("hide query", {14}),
                ):
                    partial = index.all
                    for j in reversed(range(TARGET)):
                        if j not in missing:
                            partial = index.step(partial, j, row[j])
                    candidates = index.counts(partial, i)
                    expected = (
                        {row[3]: 1, row[8]: 1}
                        if 14 in missing or len(missing) == 2
                        else current
                    )
                    assert candidates == expected
                    add(name, candidates, w)
                # The other animal contradicts every surviving description.
                assert not index.step(s, i, row[8] if w == row[3] else row[3])
            s = index.step(s, i, w)
            literal = seen.step(literal, i, w)
            assert s and bool(literal) == (i < 8)
        assert s.bit_count() == 1
    metrics = {}
    for name, t in totals.items():
        metrics[name] = {
            "n": t["n"],
            "top1": t["top1"] / t["n"],
            "coverage": t["covered"] / t["n"],
            "zero": t["miss"],
            "bits_per_word": None if t["miss"] else t["bits"] / t["n"],
        }
    prefix = words("The quick brown fox jumped over the lazy dog.")
    trace = [s.bit_count() for s in index.trace(prefix)]
    assert trace[-1] == 2 and any(list(r[:10]) == prefix for r in test)
    # A string with no motion observed yet still admits either move.
    state = list(index.trace(prefix[:4]))[-1]
    assert index.counts(state, 4) == {
        "jumped": state.bit_count() // 2,
        "ducked": state.bit_count() // 2,
    }
    return {
        "train": len(train),
        "test": len(test),
        "rules": {
            str(fields): {" ".join(k): v for k, v in table.items()}
            for fields, table in rules
        },
        "prefix": prefix,
        "trace": trace,
        "metrics": metrics,
    }


if __name__ == "__main__":
    report = json.dumps(run(), indent=2)
    Path(__file__).with_name("results.json").write_text(report + "\n")
    print(report)
