"""Separate truncation, query/key sharing and neighborhood similarity."""

import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax
from run import load, top
from semantic import STOP, incidence, counts, affinity, trials, unseen_trials
from views import edges, tally, target_scores, direction, cosine

ROOT = Path(__file__).resolve().parent
RANKS = (8, 16, 32, 64, 128, 256, 512)


def basis(matrix, rank):
    return top(matrix @ matrix.T, rank)


def project(matrix, u):
    return u @ (u.T @ matrix)


def shared(matrix, u, s):
    # Common scale cancels in the two projections of ex106.compile_head.
    root = np.sqrt(s)
    joined = np.hstack([u * root, (matrix.T @ u) / root])
    d = len(s)
    _, w = eigh(joined.T @ joined, subset_by_index=(d, 2 * d - 1))
    q, k = np.split((joined @ w) @ w.T, 2, axis=1)
    return q @ k.T


def credit(score, bank):
    a, b, c, d = bank.T
    margin = (score[a, c] - score[a, d]) + (score[b, c] - score[b, d])
    return (margin > 1e-10) + 0.5 * (np.abs(margin) <= 1e-10)


def stats(points):
    return dict(
        mean=float(points.mean()), se=float(points.std() / np.sqrt(len(points)))
    )


def evaluate(models, banks):
    result = {}
    for name, bank in banks.items():
        votes = {k: credit(v, bank) for k, v in models.items()}
        result[name] = {k: stats(v) for k, v in votes.items()}
        result[name]["head_minus"] = {
            k: stats(votes["head"] - v) for k, v in votes.items() if k != "head"
        }
    return result


def main():
    vocab, data = load()
    keep = [v for w, v in vocab.items() if w not in STOP]
    lookup = np.full(len(vocab) + 1, -1, np.int32)
    n = len(keep)
    lookup[keep] = np.arange(n)
    c = counts(incidence(data[:90000], lookup, n))
    held = incidence(data[90000:], lookup, n)
    banks = dict(random=trials(held, c.diagonal()), unseen=unseen_trials(held, c))
    rows = [x[x >= 0] for x in map(lookup.__getitem__, data)]
    directed = target_scores(tally(rows[:90000], n))
    test = edges(rows[90000:])
    shrunk = affinity(c, 90000)
    raw = shrunk * (c + 5) / c.clip(1)
    target = softmax(shrunk / 0.35, axis=1)
    m = np.log(target)
    m -= m.mean(1, keepdims=True)
    results = dict(
        words=n,
        trials={k: len(v) for k, v in banks.items()},
        distinct_token_pairs=int((test[:, 0] != test[:, 1]).sum()),
        ranks={},
    )
    u, s = basis(m, max(RANKS))
    v, t = basis(shrunk, max(RANKS))
    w, r = basis(raw, max(RANKS))
    z, _ = basis(directed, max(RANKS))
    unseen = {}
    for d in (*RANKS, n):
        if d == n:
            head = direct = m
            order = directed
            smooth, plain = shrunk, raw
        else:
            head = shared(m, u[:, :d], s[:d])
            direct = project(m, u[:, :d])
            order = project(directed, z[:, :d])
            smooth, plain = v[:, :d] * t[:d], w[:, :d] * r[:d]
        models = dict(
            head=head, direct=direct, shrunk_cos=cosine(smooth), ppmi_cos=cosine(plain)
        )
        entry = evaluate(models, banks)
        unseen[d] = credit(head, banks["unseen"])
        entry["tv"] = {
            k: float(np.abs(softmax(models[k], axis=1) - target).sum() / 2 / n)
            for k in ("head", "direct")
        }
        entry["direction"] = float(direction(order, test))
        results["ranks"][d] = entry
        print(
            d,
            *[round(entry["unseen"][key]["mean"], 4) for key in models],
            round(entry["direction"], 4),
            flush=True,
        )
    results["unseen_minus_64"] = {d: stats(v - unseen[64]) for d, v in unseen.items()}
    (ROOT / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
