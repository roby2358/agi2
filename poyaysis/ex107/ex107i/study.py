"""Estimate the arrow of time from antisymmetric pair counts."""

import numpy as np
from recognize import join

BANDS = ((1, 1), (2, 5), (6, 16))


def signed_log_odds(rows, size, band):
    counts = np.zeros(size * size, dtype=np.int32)
    for lag in range(band[0], band[1] + 1):
        keys = rows[:, :-lag].astype(np.int32) * size + rows[:, lag:]
        counts += np.bincount(keys.ravel(), minlength=size * size).astype(np.int32)
    counts = counts.reshape(size, size)
    counts[0, :] = 0
    counts[:, 0] = 0
    log_counts = np.log1p(counts.astype(np.float32))
    return log_counts - log_counts.T


def potential(odds):
    tendency = odds[:, 1:].mean(axis=1)
    gradient = tendency[:, None] - tendency[None, :]
    gradient[:, 0] = 0
    gradient[0, :] = 0
    return gradient


def score(bank):
    y = bank["y"]
    calls = np.repeat(bank["x"], y.shape[1], axis=0)
    answers = y.reshape(-1, y.shape[-1])
    signed, unsigned, potentials = [], [], []
    for band in BANDS:
        odds = signed_log_odds(bank["train"], len(bank["terms"]), band)
        potentials.append(
            join(potential(odds), calls, answers, band).reshape(y.shape[:2])
        )
        signed.append(join(odds, calls, answers, band).reshape(y.shape[:2]))
        unsigned.append(join(np.abs(odds), calls, answers, band).reshape(y.shape[:2]))
    arrow = np.mean(signed, axis=0)
    prior = np.mean(potentials, axis=0)
    return dict(
        arrow=arrow,
        immediate=signed[0],
        local=signed[1],
        intermediate=signed[2],
        beyond_immediate=np.mean(signed[1:], axis=0),
        magnitude=np.mean(unsigned, axis=0),
        potential=prior,
        residual=arrow - prior,
    )
