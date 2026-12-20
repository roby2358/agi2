"""Replay held-out predictions and check the stored choices against ex62."""

import os

os.environ.update(OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
import json
from pathlib import Path

import numpy as np
from play import generate, models
from study import compare, data, evaluate, scores

HERE = Path(__file__).resolve().parent


def verify():
    tok, x, parts, ids = data()
    assert ids == json.loads((HERE / "splits.json").read_text())
    d = json.loads((HERE / "results.json").read_text())
    h = [x[s] for s in parts[3]]
    stats = {}
    for name, model in models(HERE):
        r, [u], w = model
        if u.shape[1]:
            assert np.max(np.triu((u.T @ u) ** 2, 1)) < 0.9
        st, _ = evaluate(h, parts[3], w, u)
        assert scores(st) == r
        stats[name] = st
        print(
            name,
            generate(tok, x, name, model, "Once upon a time", 4)[:60].replace(
                "\n", " "
            ),
        )
    for pair, interval in d["intervals"].items():
        a, b = pair.split("-")
        assert compare(stats[a], stats[b]) == interval
    print("Verified all test scores and paired intervals.")


if __name__ == "__main__":
    verify()
