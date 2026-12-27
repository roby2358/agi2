"""Score paired, same-poem BPE openings with and without a supplied destination."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np

from corpus import SPECIAL, encode, split
from lexical import tokenizer
from model import load, unit


def cases(poem, tok, allowed):
    lines = [
        [x for x in encode(tok, line) if x > len(SPECIAL)] for line in poem.splitlines()
    ]
    stops = {t for t in allowed if tok.id_to_token(int(t)).endswith("</w>")}
    for i in range(1, len(lines)):
        cue, row = lines[i - 1 : i + 1]
        if not cue:
            continue
        # Require a standalone BPE unit after a gap. The prefix cannot
        # include another fragment from the same lexical unit.
        for j in range(len(row) - 1, 5, -1):
            if (
                row[j] in stops
                and tok.id_to_token(row[j - 1]).endswith("</w>")
                and row[j] not in cue
                and row[j] not in row[:4]
            ):
                yield i, cue, row[:4], row[j]
                break


def compatible(a, b):
    i, cue, prefix, plan = a
    j, other, decoy, swapped = b
    return (
        abs(i - j) >= 3
        and plan != swapped
        and {plan, swapped}.isdisjoint(cue + other + prefix + decoy)
    )


def score(a, b, topics, remove_overlap):
    _, cue, prefix, plan = a
    _, _, decoy, swapped = b
    if remove_overlap:
        cue = [x for x in cue if x not in prefix and x not in decoy]
        if not cue:
            return None
    previous = unit(topics[cue].sum(0))
    delta = unit(topics[prefix].sum(0)) - unit(topics[decoy].sum(0))
    base, right, wrong = previous @ delta, topics[plan] @ delta, topics[swapped] @ delta
    margins = np.array([base, base + right, base + wrong, right])
    return np.where(abs(margins) < 1e-6, 0.5, margins > 0)


def summarize(held, tok, allowed, topics, remove_overlap):
    records = []
    for poem in held:
        games = []
        for a, b in combinations(cases(poem, tok, allowed), 2):
            if not compatible(a, b):
                continue
            both = [score(x, y, topics, remove_overlap) for x, y in ((a, b), (b, a))]
            if all(x is not None for x in both):
                games.extend(both)
        if games:
            records.append(np.array(games))
    rates = np.array([r.mean(0) for r in records])
    draws = np.random.default_rng(9709).integers(
        len(records), size=(5000, len(records))
    )
    improvement = rates[:, 1] - rates[:, 0]
    return dict(
        poems=len(records),
        choices=sum(len(x) for x in records),
        macro=dict(
            zip(["cue", "cue_plan", "cue_swapped", "plan"], rates.mean(0).tolist())
        ),
        gain=float(improvement.mean()),
        gain_interval=np.quantile(improvement[draws].mean(1), [0.025, 0.975]).tolist(),
        improved_poems=int(sum(improvement > 1e-8)),
    )


def main():
    train, held = split()
    tok = tokenizer()
    counts = Counter(x for p in train for x in encode(tok, p) if x > len(SPECIAL))
    allowed = {x for x, n in counts.items() if n >= 5} - {
        x for x, _ in counts.most_common(64)
    }
    topics = unit(load("loop")["topics"])
    results = {
        k: summarize(held, tok, allowed, topics, flag)
        for k, flag in [("all", False), ("drop_shared_cue_tokens", True)]
    }
    print(results)
    Path("results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
