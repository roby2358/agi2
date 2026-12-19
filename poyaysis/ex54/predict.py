"""Compile context -> continuation counts and one training witness per prediction."""

import sys, json
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ex53.run import shape, key
from ex51.graphs import controls, split, transform

methods = {
    "frequency": (),
    "lexical": ("words",),
    "verb": ("v1",),
    "verbs": ("v1", "v2", "v3"),
    "direct": ("k1",),
    "pair": ("k1", "k2"),
    "recursive": ("k1", "k2", "k3"),
    "shape": ("s1", "s2", "s3"),
    "hybrid": ("v1", "s1", "k1", "v2", "s2", "k2", "v3", "s3", "k3"),
}


def contexts(prefix):
    s, v, o, _ = prefix[-1]
    yield "words", (s, o)
    for n in range(1, min(len(prefix), 3) + 1):
        tail = prefix[-n:]
        yield f"v{n}", tuple(e[1] for e in tail)
        yield f"k{n}", key(tail)
        yield f"s{n}", shape(tail)


def code(kind, value):
    return kind + json.dumps(value, separators=(",", ":"))


def fit(rows, minimum=5):
    # First pass only counts distinct-story support.
    freq = Counter()
    support = Counter()
    for row in rows.values():
        freq.update(x[1] for x in row[1:])
        support.update(
            {
                item
                for j in range(1, len(row))
                for item in contexts(row[max(0, j - 3) : j])
            }
        )
    table = {k: {} for k, c in support.items() if c >= minimum}
    del support
    for i, row in rows.items():
        for j in range(1, len(row)):
            for item in contexts(row[max(0, j - 3) : j]):
                if item in table:
                    table[item].setdefault(row[j][1], [0, i, j])[0] += 1
    return dict(freq=dict(freq), table={code(*k): v for k, v in table.items()})


def predict(model, prefix, candidates=None):
    freq = model["freq"]
    base = sum(freq.values())
    lookup = {kind: code(kind, value) for kind, value in contexts(prefix)}
    out = {}
    for name, chain in methods.items():
        scores = {v: freq.get(v, 0) / base for v in (candidates or freq)}
        used = []
        for kind in chain:
            if kind not in lookup:
                continue
            k = lookup[kind]
            if k not in model["table"]:
                continue
            counts = model["table"][k]
            total = sum(x[0] for x in counts.values())
            scores = {
                v: (10 * s + counts.get(v, (0,))[0]) / (10 + total)
                for v, s in scores.items()
            }
            used.append(k)
        best = sorted(scores, key=lambda v: (-scores[v], v))[:3]
        out[name] = (best, used)
    return out


def evaluate(model, rows):
    tally = {name: Counter(top1=0, top3=0) for name in methods}
    examples = {}
    total = 0
    for i, row in rows.items():
        j = 3 * len(row) // 4
        if j < 3:
            continue
        total += 1
        truth = row[j][1]
        answers = predict(model, row[:j])
        for name, (best, used) in answers.items():
            tally[name]["top1"] += truth == best[0]
            tally[name]["top3"] += truth in best
        best, used = answers["recursive"]
        pair = answers["pair"][0][0]
        t = tally["recursive"]
        if len(used) == 3:
            t["depth3"] += 1
        if best[0] != pair:
            t["changes"] += 1
            t["wins"] += truth == best[0]
            t["losses"] += truth == pair
        if best[0] != answers["lexical"][0][0] and answers["lexical"][1]:
            t["conflicts"] += 1
            t["structural_correct"] += truth == best[0]
            t["lexical_correct"] += truth == answers["lexical"][0][0]
        if used and truth == best[0] and truth != answers["frequency"][0][0]:
            last = used[-1]
            if best[0] in model["table"][last]:
                examples.setdefault(
                    last[:2],
                    dict(
                        story=i,
                        index=j,
                        prefix=row[j - 3 : j],
                        actual=truth,
                        ranked=best,
                        context=last,
                        count_story_index=model["table"][last][truth],
                    ),
                )
    return dict(
        total=total, contexts=len(model["table"]), scores=tally, examples=examples
    )


if __name__ == "__main__":
    train, _, test = split()
    results = {}
    for mode in controls:
        model = fit(transform(train, mode))
        r = evaluate(model, transform(test))
        results[mode] = r
        print(mode, r["total"], r["scores"])
    Path(__file__).with_name("results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
