"""Ex97x: discover partitions on construction, then score held events."""

import json
from collections import Counter
from pathlib import Path
import numpy as np
from corpus import split
from discovery import events, arrays, merge, compare, quartet
from checks import sensitivity, audit, equal_cue


def members(cues, ids):
    return [[w for w, g in zip(cues, ids) if g == j] for j in range(8)]


def experiment(train, held):

    freq = Counter(r[1] for r in train)
    cues = sorted(freq, key=lambda w: (-freq[w], w))[:64]
    tasks = {"next": 2, "content": 3}
    panels = {k: arrays(train, held, cues, j) for k, j in tasks.items()}
    groups = {k: merge(counts) for k, (counts, _) in panels.items()}
    equal = {k: merge(equal_cue(c)) for k, (c, _) in panels.items()}
    arms = dict(pooled=np.zeros(64, int), identity=np.arange(64), **groups)
    return dict(
        equal={
            k: dict(
                groups=members(cues, equal[k]),
                scores=compare(c, d, dict(arms, equal=equal[k]), "equal"),
                fixed=audit(c, d, dict(arms, equal=equal[k]), "equal"),
            )
            for k, (c, d) in panels.items()
        },
        sensitivity={k: sensitivity(train, j) for k, j in tasks.items()},
        fixed={k: audit(c, d, arms, k) for k, (c, d) in panels.items()},
        construction_events=len(train),
        held_events=len(held),
        quartet={k: quartet(train, held, j) for k, j in tasks.items()},
        groups={k: members(cues, ids) for k, ids in groups.items()},
        evaluation={k: compare(c, d, arms, k) for k, (c, d) in panels.items()},
    )


if __name__ == "__main__":
    r = experiment(*(list(events(poems)) for poems in split()))
    Path(__file__).with_name("results.json").write_text(
        json.dumps(r, indent=2, allow_nan=False) + "\n"
    )
    for k in r["evaluation"]:
        print(k, r["evaluation"][k]["all"]["bits"])
        print("equal weighted", r["equal"][k]["scores"]["all"])
        print("fixed", r["equal"][k]["fixed"]["all"])
