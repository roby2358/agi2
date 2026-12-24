"""Prediction-relative clause slots in frozen Daughter, ex80."""

import json
from pathlib import Path

import numpy as np

from alignment import HEADS
from induction import Daughter, torch

CHANNELS = HEADS + ["copy"]
ARMS = {
    "intact": (),
    "L0": ("layers.0.",),
    "L1": ("layers.1.",),
    "pointer": ("pointer.",),
    "all": ("layers.", "pointer."),
}


def ablate(m, prefixes):
    weights = m.W.copy()
    for key, w in m.W.items():
        if key.endswith(".k") and key.startswith(prefixes):
            weights[key] = w.clone()
            weights[key][:64] = 0
    return Daughter(weights, {"vocab": m.vocab, "config": m.c})


def hanzi(m, rng, n, length):
    pool = [i for i, c in enumerate(m.vocab) if "\u4e00" <= c <= "\u9fff"]
    return np.stack([rng.choice(pool, length, replace=False) for _ in range(n)])


def clauses(m, n):
    rng = np.random.default_rng(8180)
    ids = hanzi(m, rng, n, 32)
    starts = np.cumsum(
        np.column_stack([np.zeros(n, int), rng.integers(6, 10, (n, 3))]), axis=1
    )
    ids[np.arange(n)[:, None], starts] = m.encode("~，。，")
    return ids, starts


def attention(m, ids):
    cache = {}
    m.forward(torch.as_tensor(ids), cache)
    return np.stack([cache[k].numpy() for k in CHANNELS], axis=1)


def slot_rows(m, ids, starts):
    # Predict slots 1..5 at the last delimiter and four subsequent queries.
    a = attention(m, ids)
    rows = np.arange(len(ids))[:, None]
    query = starts[:, -1, None] + np.arange(5)
    selected = a[rows, :, query, :].transpose(0, 2, 1, 3)
    source = starts[:, :-1, None] + np.arange(1, 6)
    slots = np.take_along_axis(
        selected[:, :, :, None, :], source[:, None, None, :, :], axis=-1
    ).sum(3)
    pos = np.arange(ids.shape[1])
    eligible = (pos < starts[:, -1, None]) & ~(pos == starts[:, :, None]).any(1)
    total = (selected * eligible[:, None, None, :]).sum(-1)
    return slots, total, selected.sum(-1)


def survey(m, ids, starts):
    chunks = [
        slot_rows(m, ids[i : i + 100], starts[i : i + 100])
        for i in range(0, len(ids), 100)
    ]
    slots, total, mass = [np.concatenate(x) for x in zip(*chunks)]
    return {
        "raw": slots.mean(0).tolist(),
        "prior": (slots / total[..., None]).mean(0).tolist(),
        "five": (slots / slots.sum(-1, keepdims=True)).mean(0).tolist(),
        "mass": mass.mean(0).tolist(),
    }


def controls(m, n, width):
    # For each adjacent pair of offsets move both delimiters independently.
    rng = np.random.default_rng(8181)
    base = hanzi(m, rng, n, 21)
    base[:, 0] = m.id["~"]
    result = []
    for k in range(1, 7 - width):
        j = 5 + width + k
        t = j + np.resize([6, 7], n)
        grid = np.tile(base[:, None, None, :], (1, width, width, 1))
        for d in range(width):
            grid[np.arange(n), d, :, t - k + 1 - d] = m.id["。"]
            grid[:, :, d, j - k - d] = m.id["，"]
        result.append((grid, j, t))
    return result


def interaction(m, grid, j, t):
    # Model softmax cancels in the ratio. Reference position 2 precedes both moves.
    width = grid.shape[1]
    ratios = []
    for i in range(0, len(t), 32):
        a = attention(m, grid[i : i + 32].reshape(-1, grid.shape[-1]))
        query = np.repeat(t[i : i + 32], width**2)
        selected = a[np.arange(len(a)), :, query]
        ratios.append(
            np.log(selected[:, :, j] / selected[:, :, 2]).reshape(
                -1, width, width, len(CHANNELS)
            )
        )
    x = np.concatenate(ratios)
    # Adjacent match advantage, or centered peak with both neighbors removed.
    weights = (
        np.array([1, -1]) / np.sqrt(2) if width == 2 else np.array([-0.5, 1, -0.5])
    )
    diff = np.einsum("i,nijh,j->nh", weights, x, weights)
    rng = np.random.default_rng(8182)
    lo, hi = np.quantile(
        diff[rng.integers(len(diff), size=(2000, len(diff)))].mean(1),
        [0.025, 0.975],
        axis=0,
    )
    return np.stack([diff.mean(0), lo, hi], axis=1).tolist()


def main():
    m = Daughter.load("../ex76")
    ids, starts = clauses(m, 2000)
    grids = controls(m, 512, 2)
    centered = controls(m, 512, 3)
    out = {"channels": CHANNELS}
    for name, prefixes in ARMS.items():
        model = ablate(m, prefixes)
        res = out[name] = survey(model, ids, starts)
        res["contrasts"] = [interaction(model, *g) for g in grids]
        res["peaks"] = [interaction(model, *g) for g in centered]
        print(
            name,
            "prior",
            np.round(np.diagonal(res["prior"], axis1=1, axis2=2) * 100, 2),
            "contrast",
            np.round(np.array(res["contrasts"])[:, :, 0], 4),
            flush=True,
        )
    Path("prediction_slots.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
