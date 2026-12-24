"""Cross corrected first-layer rules with the expanded second-layer C tables."""

import json
from pathlib import Path

import numpy as np

from compose import Daughter, balanced, decode, draw, first, torch
from exceptions import exact, first_lookup, predict
from refine import metrics, trace
from residuals import expand


def report(ref, preds):
    gold = ref.argmax(-1)
    same = {k: v.argmax(-1) == gold for k, v in preds.items()}
    both = same["combined"]
    split = {}
    for i in (False, True):
        for j in (False, True):
            mask = (same["first"] == i) & (same["second"] == j)
            split[f"first_{int(i)}_second_{int(j)}"] = [
                int(mask.sum()),
                int(both[mask].sum()),
            ]
    rng = np.random.default_rng(8143)
    boot = rng.choice(both.mean(1), (4000, len(ref))).mean(1)
    return {
        "scores": {
            k: metrics(v.reshape(-1, 384), ref.reshape(-1, 384))
            for k, v in preds.items()
        },
        "paired_counts": split,
        "combined_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "product": float(same["first"].mean() * same["second"].mean()),
    }


def main():
    m = Daughter.load("../ex76")
    ids = torch.cat([draw(m, 8140, 96), draw(m, 8141, 96), balanced(8142, 48)])
    rows = set(map(tuple, ids.tolist()))
    assert len(rows) == len(ids) and rows.isdisjoint(
        map(tuple, np.load("build/fit.npz")["ids"].tolist())
    )
    with np.load("build/discovered_frequency.npz") as p:
        tables = expand(p)
    ref = m.forward(ids).exp().numpy()
    np.testing.assert_allclose(
        predict(m, ids, exact(m)), ref.reshape(-1, 384), atol=1e-12, rtol=0
    )
    channels = trace(ids.numpy(), [256, 1, 1, 15, 0, 9])[1][:, 130:].reshape(
        len(ids), 64, 4, 128
    )
    delta = torch.tensor(channels[:, :, 2] + channels[:, :, 3])
    x = first(m, ids)
    approx = first_lookup(m, ids, tables)
    preds = {
        "first": predict(m, ids, tables).reshape(ref.shape),
        "second": decode(m, ids, x + delta).numpy(),
        "combined": decode(m, ids, approx + delta).numpy(),
    }
    result = {
        name: report(ref[i], {k: v[i] for k, v in preds.items()})
        for name, i in [("poems", slice(192)), ("balanced", slice(192, None))]
    }
    print(result)
    Path("combined.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
