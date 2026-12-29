"""Compare every ordered sequence with the direct simulator, including losing plans."""

import json
import numpy as np
from study import WORLD, END, STATES, compile_clause, backups, ROOT
from oracle import step, ACTIONS, NOISE

result = {}
for n in [0, 4, 8]:
    actions = ACTIONS + NOISE[:n]
    transition = np.array([[WORLD.index(step(s, a)) for a in actions] for s in WORLD])
    mat = np.array([compile_clause(a) for a in actions])
    zero = np.zeros((len(mat), len(WORLD)))
    counts = []
    for target in END[:2]:
        # Append the next action in the oracle. The planner prepends.
        forward = np.arange(len(STATES))[None, :]
        for block in backups(mat, target, zero, zero):
            forward = transition[forward].transpose(0, 2, 1).reshape(-1, len(STATES))
            truth = forward == WORLD.index(target)
            np.testing.assert_array_equal(truth, block[:, 0, : len(STATES)])
            counts.append([truth.size, int(truth.sum())])
    result[n] = counts
print(
    sum(n for rows in result.values() for n, k in rows), "sequence/goal checks passed"
)
(ROOT / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
