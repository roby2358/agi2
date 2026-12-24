"""Do classes from the fit contexts preserve predictions in unseen contexts?"""

import json
from pathlib import Path

import numpy as np

from data import Daughter, torch
from probes import forward, tv


def matched(labels, rng):
    groups = [rng.permutation(np.flatnonzero(labels == i)) for i in np.unique(labels)]
    groups = [g for g in groups if len(g) > 1]
    a = np.concatenate(groups)
    b = np.concatenate([np.roll(g, 1) for g in groups])
    # Same targets, with class membership ignored. Avoid unchanged tokens.
    for _ in range(1000):
        c = rng.permutation(b)
        if (a != c).all():
            return np.stack([a, b, c])
    raise ValueError("Could not derange targets")


def measure(m, ctx, lag, h, pairs):
    batches = []
    for chunk in pairs.T.split(32):
        ids = ctx.repeat(len(chunk), 1)
        ids[:, -1 - lag] = chunk[:, 0].repeat_interleave(len(ctx))
        p, _, _ = forward(m, ids, {})
        row = []
        for target in chunk.T[1:]:
            other = ids.clone()
            other[:, -1 - lag] = target.repeat_interleave(len(ctx))
            _, u, _ = forward(m, other, {})
            y = forward(m, ids, {h: u[h]})[0]
            row.append(tv(p, y))
        batches.append(torch.stack(row, 1))
    values = torch.cat(batches).reshape(-1, len(ctx), 2)
    return {
        "pairs": len(pairs.T),
        "mean_tv": values.mean((0, 1)).tolist(),
        "contexts_lower": int((values.mean(0)[:, 0] < values.mean(0)[:, 1]).sum()),
    }


if __name__ == "__main__":
    m = Daughter.load("../ex76")
    ctx = torch.tensor(np.load("build/probe.npz")["ids"][:16, :16])
    rng = np.random.default_rng(8064)
    results = {}
    for lag, heads in zip([1, 7], np.load("build/classes.npy")):
        results[lag] = [
            measure(m, ctx, lag, h, torch.tensor(matched(labels, rng)))
            for h, labels in enumerate(heads)
        ]
        print(lag, results[lag], flush=True)
    Path("transfer.json").write_text(json.dumps(results, indent=1) + "\n")
