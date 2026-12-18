"""Grounded passage check. The answer is stripped before extracting edges."""

import json
import re
from collections import defaultdict

from landscape import ROOT, WORDS

training = ROOT.parent / "semantic/resources/training"


# Each extractor returns relation instances, a requested endpoint and its relation.
def extract(text):
    if m := re.search(r"First came the (\w+), then the (\w+), then the (\w+)\.", text):
        a, b, c = m.groups()
        return "map", [(a, "next", b), (b, "next", c)], ("previous", c)
    if m := re.search(
        r"from the (\w+) to the (\w+) goes past the (\w+)\. (\w+) ran", text
    ):
        a, b, c, d = m.groups()
        return "path", [(a, "via", c), (d.lower(), "reaches", b)], ("reaches", b)
    if m := re.search(
        r"put the (\w+) in a (\w+) bag and the (\w+) in a (\w+) bag\. \w+ wanted the (\w+)",
        text,
    ):
        a, b, c, d, w = m.groups()
        return "bag", [(a, "stored", b), (c, "stored", d)], ("stored", w)
    if m := re.search(
        r"a (\w+) circle above a (\w+) square.*a (\w+) star below the square", text
    ):
        a, b, c = m.groups()
        return "drawing", [(a, "above", b), (b, "above", c)], ("middle", c)


def answer(edges, query):
    v, x = query
    if v == "stored":
        return next(b for a, r, b in edges if a == x and r == v)
    return next(
        a for a, r, b in edges if b == x and (r == v or v in ("middle", "previous"))
    )


def run():
    lines = (training / "primer.txt").read_text().splitlines()
    words = set(re.findall("[a-z]+", " ".join(lines).lower()))
    assert words == set(WORDS)
    records = []
    for line in lines:
        prefix, _, rest = line.partition("?")
        parsed = extract(prefix)
        if not parsed:
            continue
        kind, edges, q = parsed
        gold = rest.strip().lower().split(".")[0].split()[1]
        result = answer(edges, q)
        records.append((kind, edges, q, gold, result))
    hand = {
        "map": ("beach", "school", "kitchen"),
        "path": ("kitchen", "shop", "stream", "jane"),
        "bag": ("stones", "purple", "balls", "gray"),
        "drawing": ("orange", "green", "yellow"),
    }
    checks = {}
    for k, expected in hand.items():
        sample = next(r for r in records if r[0] == k)
        assert {w for a, v, b in sample[1] for w in (a, b)} == set(expected)
        checks[k] = sample
    # Group passages into overlapping local spaces by shared argument labels.
    report = {}
    for size in [1000, 3000]:
        # Nested frequency lists. Quoted spelling exercises contribute word counts only.
        from collections import Counter

        vocab = set(
            dict(
                Counter(re.findall("[a-z]+", " ".join(lines).lower())).most_common(size)
            )
        )
        senses = defaultdict(set)
        index = defaultdict(list)
        stats = defaultdict(Counter)
        for i, (k, edges, q, gold, pred) in enumerate(records):
            if not all(a in vocab and b in vocab for a, v, b in edges):
                continue
            stats[k]["answered"] += 1
            stats[k]["right"] += int(pred == gold)
            for a, v, b in edges:
                for w in (a, b):
                    senses[w].add(v)
                    index[w].append(i)
        report[size] = dict(
            by_frame=stats,
            connected_words=len(index),
            multiple_relation_types=sum(len(x) > 1 for x in senses.values()),
            roles={w: sorted(v) for w, v in sorted(senses.items())},
        )
    print(
        {
            k: (v["connected_words"], v["multiple_relation_types"], v["by_frame"])
            for k, v in report.items()
        }
    )
    with open("results/primer.json", "w") as f:
        json.dump(dict(audit=checks, report=report), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
