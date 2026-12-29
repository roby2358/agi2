"""Additional diagnostic: remove the future predictable in the evaluator space."""

import json
import numpy as np
from study import prepare, fit, lines, contexts, candidates, average, ci
from corpus import ROOT

train, ind, test, s, t, ids, e, judge = prepare()
m = fit(train, s)
expected = fit(ind, t)
past_eval = {i: lines(p, t) for g, i, p in test}
freq = np.log(s["f"][ids])
grammar = s["grammar"][ids]
lookup = {w: j for j, w in enumerate(s["terms"][ids])}
rows = []
groups = []
for g, i, j, line, past, future, _, _ in contexts(test, s, t):
    if line[2] not in lookup:
        continue
    j0 = lookup[line[2]]
    p, d = candidates(line[:2], past, s, ids, e, m)
    topic = d["topic"]
    dist = (
        (freq - freq[j0]) ** 2
        + 2 * (1 - grammar @ grammar[j0])
        + 4 * (topic - topic[j0]) ** 2
    )
    dist[j0] = np.inf
    alt = np.argsort(dist)[:7]
    x = past_eval[i]
    pred = np.r_[x[j - 1], x[j - 4 : j].mean(0), 1] @ expected
    y = future[0].mean(0)

    def margin(z):
        v = judge @ z
        return v[j0] - v[alt].mean()

    rows.append([margin(y), margin(pred), margin(y - pred)])
    groups.append(g)
result = {
    k: ci(z)
    for k, z in zip(
        ["future", "expected", "innovation"],
        average(np.array(groups), np.array(rows)).T,
    )
}
print(result)
(ROOT / "innovation.json").write_text(json.dumps(result, indent=2) + "\n")
