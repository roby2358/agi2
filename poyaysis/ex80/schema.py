"""Clamp lookup fields and measure within-key variation in new backgrounds."""

import json
from pathlib import Path

import numpy as np

from compose import Daughter, context, gates, observe, torch


def masks(lag):
    j = -1 - lag
    basic = {-1, j}
    extended = basic | {j - 1, -2}
    return {
        "original": basic,
        "key_prior": basic | {j - 1},
        "query_prior": basic | {-2},
        "both": extended,
        "two_each": extended | {j - 2, -3},
        "suffix": set(range(j - 1, 0)),
        "plus_four": set(range(j - 5, 0)),
    }


def clamp(anchors, backgrounds, positions):
    ids = backgrounds.repeat(len(anchors), 1)
    cols = sorted(positions)
    ids[:, cols] = anchors[:, cols].repeat_interleave(len(backgrounds), 0)
    return ids


def collect(m, ids, lag):
    j = -1 - lag
    blocks = []
    for batch in ids.split(128):
        x = context(m, batch)
        parts = []
        for h in range(2):
            a, v = observe(m, x, h)
            score = m._scores(x, f"layers.1.heads.{h}", h)[:, -1, j].numpy()
            parts.append(
                [score[:, None], gates(a)[:, -1, j, None], v[:, j], (a @ v)[:, -1]]
            )
        blocks.append(parts)
    return [
        [np.concatenate([b[h][k] for b in blocks]) for k in range(4)] for h in range(2)
    ]


def variation(values, n):
    grouped = values.reshape(n, -1, values.shape[1])
    return float(grouped.var(axis=1, ddof=0).sum(1).mean())


def main():
    m = Daughter.load("../ex76")
    rows = torch.tensor(np.load("build/select.npz")["ids"][:, :24])
    anchors, backgrounds = rows[:48], rows[48:72]
    out = {}
    for lag in (1, 7, 15):
        result = {}
        for name, fields in masks(lag).items():
            obs = collect(m, clamp(anchors, backgrounds, fields), lag)
            result[name] = [
                {
                    key: {
                        "within": variation(v, len(anchors)),
                        "fraction": variation(v, len(anchors)) / variation(v, 1),
                    }
                    for key, v in zip(("score", "gate", "value", "output"), obs[h])
                }
                for h in range(2)
            ]
        out[lag] = result
        print(lag, result, flush=True)
    Path("schema.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
