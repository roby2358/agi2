"""Recover joint discovery metadata without retaining the dense ex59 registry."""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false"
)
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("ex62", "ex60")] + [
    str(HERE.parent)
]
from block import BASE
from study import data

from ex59.discover import extract


def pool(train, x, rows):
    path = HERE / "pool.json"
    if not path.exists():
        reg = json.loads((BASE / "registry.json").read_text())
        assert reg["source_rows"] == rows
        candidates = []
        for g in reg["clusters"]:
            m = reg["candidates"][g["rep"]]
            if m["rank"] == 1 and g["stories"] >= 2:
                candidates.append(
                    dict(**m, rep=g["rep"], stories=g["stories"], support=g["support"])
                )
        candidates.sort(
            key=lambda m: (-m["stories"], -m["support"], m["error"], m["rep"])
        )
        path.write_text(json.dumps(candidates) + "\n")
    records = json.loads(path.read_text())
    directions = []
    for m in records:
        s = train[m["story"]]
        j = m["offset"]
        u, err = next(
            (v, e) for d, v, e, k in extract(x[s[j : j + 16]]) if d == m["lags"]
        )
        assert u.shape == (64, 1) and abs(err - m["error"]) < 1e-7
        directions.append(u[:, 0])
    return records, np.column_stack(directions)


def corpus():
    tok, x, parts, ids = data(1800)
    train = parts[0] + parts[1]
    rows = ids["discovery"] + ids["fit"]
    records, u = pool(train, x, rows)
    return (
        tok,
        x,
        [train, *parts[2:]],
        {"train": rows, "selection": ids["selection"], "test": ids["test"]},
        records,
        u,
    )


if __name__ == "__main__":
    *_, records, u = corpus()
    c = (u.T @ u) ** 2
    chosen = []
    for i in range(len(records)):
        if all(c[i, j] < 0.90 for j in chosen):
            chosen.append(i)
    print(len(records), len(chosen))
