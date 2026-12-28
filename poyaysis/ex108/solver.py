"""Fuzzy candidate selection with frozen ex107 operators."""

import sys
from pathlib import Path
import numpy as np
from scipy.special import softmax, log_expit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ex107"))
from recognize import BANDS, model
from heads import generate

LENGTH = 12
MODES = "ABCD"


def load_space():
    terms, e, t = model()
    space = e @ t
    return terms, space, space @ e.T


def unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


def calibration(space, calls, answers):
    real = np.empty((len(calls), LENGTH, len(BANDS)))
    shifted = np.empty_like(real)
    for h, z in enumerate(space):
        anchor = unit(z[calls].sum(1))
        total = np.zeros_like(anchor)
        for j in range(LENGTH):
            total += z[answers[:, j]]
            current = unit(total)
            real[:, j, h] = (anchor * current).sum(1)
            shifted[:, j, h] = (anchor * np.roll(current, 1, axis=0)).sum(1)
    return [
        profile(a, b)
        for a, b in zip(real.transpose(1, 0, 2), shifted.transpose(1, 0, 2))
    ]


def profile(a, b):
    separation = (a.mean(0) - b.mean(0)).clip(0)
    upper = np.percentile(a.mean(1), [95, 99])
    return dict(
        real=a.mean(0).tolist(),
        random=b.mean(0).tolist(),
        weights=(separation / separation.sum()).tolist(),
        quantiles=np.percentile(a, np.arange(101), axis=0).T.tolist(),
        upper=upper.tolist(),
    )


def constraints(cosines, p):
    ranks = np.column_stack(
        [
            np.interp(s, q, np.arange(101) / 100)
            for s, q in zip(cosines.T, p["quantiles"], strict=True)
        ]
    )
    # Weighted geometric mean of four memberships, in log space.
    support = np.log(0.05 + 0.95 * np.minimum(ranks / 0.9, 1)) @ p["weights"]
    low, high = p["upper"]
    exclusion = log_expit(
        (high - cosines.mean(1)) * np.log(19) / max(high - low, 1e-10)
    )
    return support, exclusion


def proposal(heads, past):
    votes = [
        head[past[-hi : len(past) - lo + 1]].mean(0)
        for head, (lo, hi) in zip(heads, BANDS, strict=True)
        if len(past) >= lo
    ]
    combined = np.mean(votes, axis=0)
    combined[0] = -np.inf
    ids = np.argsort(-combined, kind="stable")[:32]
    return ids, (combined[ids] + votes[0][ids]) * 0.5


def solve(heads, space, profiles, call, seed, mode):
    if mode == "A":
        return generate(heads, call, LENGTH, seed)
    rng = np.random.default_rng(seed)
    anchor = unit(space[:, call].sum(1))
    total = np.zeros_like(anchor)
    past = list(call)
    for p in profiles:
        ids, score = proposal(heads, past)
        if mode in ("C", "D"):
            candidate = unit(total[:, None, :] + space[:, ids])
            similarities = np.einsum("hd,hnd->nh", anchor, candidate)
            support, exclusion = constraints(similarities, p)
            score += support
            if mode == "D":
                score += exclusion
        token = int(rng.choice(ids, p=softmax(score)))
        total += space[:, token]
        past.append(token)
    return past[len(call) :]
