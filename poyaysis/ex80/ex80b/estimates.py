"""Filler bootstrap and paired group summaries."""

import numpy as np


def summary(values):
    # First dimension is the matched filler. Retain every cue within a draw.
    values = np.asarray(values)
    rng = np.random.default_rng(8081)
    indices = rng.integers(len(values), size=(2000, len(values)))
    means = values[indices].mean(1)
    return dict(
        mean=values.mean(0).tolist(),
        ci=np.quantile(means, [0.025, 0.975], axis=0).tolist(),
    )


def report(rows):
    result = {}
    for k in rows[0]:
        a = np.stack([row[k] for row in rows], 1)
        result[k] = dict(**summary(a.mean(1)), by_group=a.mean(0).tolist())
    return result
