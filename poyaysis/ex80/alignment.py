"""Test whether query and source offsets interact across clause boundaries."""

import json
from pathlib import Path

import numpy as np

from induction import ARMS, Daughter, Intervention, torch

HEADS = [f"layers.{l}.heads.{h}" for l in range(2) for h in range(2)]
SOURCE, QUERY, CONTROL = 9, 19, 2


def attention(model, ids):
    cache = {}
    model.forward(torch.as_tensor(ids), cache)
    return np.stack([cache[h].numpy() for h in HEADS], axis=1)


def probes(m, n):
    rng = np.random.default_rng(8170)
    pool = [i for i, c in enumerate(m.vocab) if c.isalpha()]
    base = np.stack([rng.choice(pool, QUERY + 1, replace=False) for _ in range(n)])
    base[:, 0] = m.id["~"]
    grid = np.tile(base[:, None, None, :], (1, 5, 5, 1))
    for d in range(5):
        grid[:, d, :, QUERY - d - 1] = np.resize(m.encode("，，。。"), n)[:, None]
        grid[:, :, d, SOURCE - d - 1] = np.resize(m.encode("，。"), n)[:, None]
    return grid


def contrasts(scores):
    # query offset × candidate offset. Equal marginal weights cancel main effects.
    def diagonal(x):
        k = x.shape[-1]
        return (k * np.trace(x, axis1=-2, axis2=-1) - x.sum((-1, -2))) / (k * (k - 1))

    opening = scores[..., 0] - scores[..., 1:].mean(-1)
    return {
        "opening_query": opening[..., 0],
        "inside_query": opening[..., 1:].mean(-1),
        "opening_interaction": opening[..., 0] - opening[..., 1:].mean(-1),
        "opening": scores[..., 0].mean(-1) - scores[..., 1:].mean((-1, -2)),
        "match": diagonal(scores),
        "interior": diagonal(scores[..., 1:, 1:]),
        "third": scores[..., 2, 2]
        - scores[..., 2, [1, 3]].mean(-1)
        - scores[..., [1, 3], 2].mean(-1)
        + scores[..., [1, 3], :][..., [1, 3]].mean((-1, -2)),
    }


def estimate(x):
    # Resample entire strings, keeping each grid of 25 interventions together.
    rng = np.random.default_rng(8171)
    draws = rng.integers(len(x), size=(2000, len(x)))
    lo, hi = np.quantile(x[draws].mean(1), [0.025, 0.975], axis=0)
    return np.stack([x.mean(0), lo, hi], axis=1).tolist()


def controlled(model, grid):
    ratios = []
    for batch in torch.as_tensor(grid.reshape(-1, QUERY + 1)).split(100):
        a = attention(model, batch)[:, :, QUERY]
        ratios.append(np.log(a[:, :, SOURCE] / a[:, :, CONTROL]))
    scores = np.concatenate(ratios).reshape(len(grid), 5, 5, 4).transpose(0, 3, 1, 2)
    return {k: estimate(v) for k, v in contrasts(scores).items()} | {
        "means": scores.mean(0).tolist()
    }


def observed(m, ids):
    # All causal positions at lag >= 2, including delimiters as candidates.
    a = attention(m, ids)
    marks = np.isin(ids, m.encode("~。，"))
    word = np.array([c.isalpha() for c in m.vocab])[ids]
    t = np.arange(ids.shape[1])
    last = np.maximum.accumulate(np.where(marks, t, -100), axis=1)
    offset = t - last
    opening = (offset == 1) & word
    lag = t[:, None] - t[None, :]
    eligible = (lag >= 2)[None, :, :] & word[:, :, None]
    mask = eligible & opening[:, None, :]

    def mass(weights, mask):
        return (weights * mask[:, None]).sum((0, 2, 3))

    total = mass(a, eligible)
    after_marker = np.pad(marks[:, :-1], ((0, 0), (1, 0)))
    distant = (lag >= 2)[None, :, :]
    result = {
        "after_marker_all": (
            mass(a, distant & after_marker[:, None, :]) / mass(a, distant)
        ).tolist(),
        "opening_mass": (mass(a, mask) / total).tolist(),
        "opening_slots": float(mask.sum() / eligible.sum()),
    }
    for start in (1, 2):
        valid = word & (offset >= start) & (offset <= 5)
        pairs = (
            valid[:, :, None]
            & valid[:, None, :]
            & (last[:, :, None] > last[:, None, :])
        )
        matched = pairs & (offset[:, :, None] == offset[:, None, :])
        denom = mass(a, pairs)
        # Mean attention for each fixed (query index, candidate index) among eligible sequences.
        counts = pairs.sum(0)
        rate = matched.sum(0) / np.maximum(counts, 1)
        result[f"offsets_{start}_5"] = {
            "pairs": int(counts.sum()),
            "match": (mass(a, matched) / denom).tolist(),
            "position_baseline": (mass(a, pairs * rate) / denom).tolist(),
        }
    return result


def main():
    m = Daughter.load("../ex76")
    ids = np.load("build/test.npz")["ids"]
    grid = probes(m, 512)
    out = {"heads": HEADS}
    for name in ("intact", "heads_cut"):
        model = Intervention(m, *ARMS[name])
        out[name] = {"poems": observed(model, ids), "grid": controlled(model, grid)}
        print(name, out[name]["poems"], flush=True)
        for k, v in out[name]["grid"].items():
            if k != "means":
                print(k, np.round(v, 4), flush=True)
    Path("alignment.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
