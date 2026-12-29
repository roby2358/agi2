"""Post hoc locator for explicit shared predicates. Does not label sublation."""

from collections import defaultdict
import json
import numpy as np
from .survey import ROOT
from corpus import poems
from study import ci

LEXICON = set(
    "both together alike equal equally same inseparable neither each union united".split()
)
rows = json.loads((ROOT / "contexts.json").read_text())
books = [sum(p, []) for _, p in poems()]
hits = defaultdict(list)
examples = []
for i, record in enumerate(rows):
    x = books[record["poem"]]
    start = record["position"]
    end = start + len(record["span"].split())
    if end + 12 > len(x) or start < 12:
        continue
    before = LEXICON.intersection(x[start - 12 : start])
    after = LEXICON.intersection(x[end : end + 12])
    background = [
        bool(LEXICON.intersection(x[j : j + 12])) for j in range(0, len(x) - 11, 12)
    ]
    hits[record["poem"]].append([bool(before), bool(after), np.mean(background)])
    if after:
        examples.append(i)
a = np.array([np.mean(z, axis=0) for z in hits.values()])
out = dict(
    n=sum(map(len, hits.values())),
    poems=len(hits),
    indices=examples,
    before_after_background=a.mean(0).tolist(),
    vs_before=ci(a[:, 1] - a[:, 0]),
    vs_background=ci(a[:, 1] - a[:, 2]),
)
print(out)
(ROOT / "scope.json").write_text(json.dumps(out, indent=2) + "\n")
