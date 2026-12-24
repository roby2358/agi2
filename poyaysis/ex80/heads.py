"""Measure each head's need for distributed retrieval on a fresh stream."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from data import Daughter, draw
from refine import trace
from sweep import run
import numpy as np


def main():
    m = Daughter.load("../ex76")
    inputs = draw(m, 8040, 96)
    ids = inputs.numpy()
    for split in ("fit", "select", "test", "stress"):
        assert not set(map(tuple, ids)) & set(
            map(tuple, np.load(f"build/{split}.npz")["ids"])
        )
    cache = {}
    ref = m.forward(inputs, cache).exp().numpy().reshape(-1, 384)
    positions = np.arange(64)
    far = positions[:, None] - positions >= 8
    out = {}
    for name in ("rules", "numeric"):

        def check(mask):
            pred = (
                trace(ids, [256, 1, 1, mask])[2]
                if name == "rules"
                else run((12, 256, mask), ids)
            )
            return (pred.argmax(1) == ref.argmax(1)).reshape(96, 64).mean(1), float(
                np.abs(pred - ref).sum(1).mean() / 2
            )

        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(check, range(16)))
        heads = []
        for i in range(4):
            deltas = []
            for mask in range(16):
                if mask & (1 << i):
                    continue
                k = mask.bit_count()
                deltas.append(
                    (rows[mask | (1 << i)][0] - rows[mask][0]) / (4 * math.comb(3, k))
                )
            change = sum(deltas)
            rng = np.random.default_rng(8040)
            interval = np.quantile(
                rng.choice(change, (2000, 96)).mean(1), [0.025, 0.975]
            )
            a = cache[f"layers.{i // 2}.heads.{i % 2}"].numpy()
            heads.append(
                dict(
                    layer=i // 2 + 1,
                    head=i % 2 + 1,
                    far=float((a * far).sum(-1)[:, 16:].mean()),
                    mean_peak=float(a.max(2)[:, 16:].mean()),
                    alone=float((rows[1 << i][0] - rows[0][0]).mean()),
                    marginal=float(change.mean()),
                    interval=interval.tolist(),
                )
            )
        out[name] = dict(
            heads=heads,
            combinations=[
                dict(mask=i, agreement=float(v.mean()), tv=tv)
                for i, (v, tv) in enumerate(rows)
            ],
        )
        print(name, heads, flush=True)
    Path("heads.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
