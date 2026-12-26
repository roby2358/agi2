"""Post hoc weighting and support controls for the fixed partitions."""

from collections import Counter
import numpy as np
from discovery import arrays, PAIRINGS, FOUR, loss, aggregate, interval


def equal_cue(counts):
    return counts / counts.sum(1, keepdims=True)


def losses(counts):
    return [loss(counts, np.array(g)) for g in PAIRINGS.values()]


def sensitivity(train, column):
    rows = [r for r in train if r[1] in FOUR]
    counts, _ = arrays(rows, [], FOUR, column)
    poems, group = np.unique([r[0] for r in rows], return_inverse=True)
    cues = np.array([FOUR.index(r[1]) for r in rows])
    _, targets = np.unique([r[column] for r in rows], return_inverse=True)
    rng = np.random.default_rng(97001)
    winners = Counter()
    for _ in range(1000):
        draws = np.bincount(
            rng.integers(len(poems), size=len(poems)), minlength=len(poems)
        )
        x = np.zeros_like(counts)
        np.add.at(x, (cues, targets), draws[group])
        if not x.sum(1).all():
            winners["missing"] += 1
            continue
        for name, y in [("count", x), ("equal", equal_cue(x))]:
            scores = losses(y)
            winners[name + "_" + list(PAIRINGS)[np.argmin(scores)]] += 1
    return dict(
        equal_loss=dict(zip(PAIRINGS, losses(equal_cue(counts)))),
        bootstrap_winners=dict(winners),
    )


def fixed(counts, ids, data):
    x = aggregate(counts, ids)
    marginal = counts.sum(0) + 0.5
    p = 0.5 * (x / x.sum(1, keepdims=True) + marginal / marginal.sum())
    return -np.log2(p[ids[data[:, 1]], data[:, 2]])


def audit(counts, data, arms, selected):
    bits = {name: fixed(counts, g, data) for name, g in arms.items()}
    rng = np.random.default_rng(9799)
    bits["shuffled"] = np.mean(
        [fixed(counts, rng.permutation(arms[selected]), data) for _ in range(256)], 0
    )
    observed = counts[data[:, 1], data[:, 2]] > 0
    missing = data[:, 2] == counts.shape[1] - 1
    result = {}
    for name, mask in [
        ("all", np.ones(len(data), bool)),
        ("seen", observed),
        ("novel", ~observed & ~missing),
        ("unseen_target", missing),
    ]:
        if not mask.any():
            continue
        gains = {k: v[mask] - bits[selected][mask] for k, v in bits.items()}
        result[name] = dict(
            n=int(mask.sum()),
            gain={k: float(v.mean()) for k, v in gains.items()},
            limits={k: interval(data[mask, 0], v) for k, v in gains.items()},
        )
    return result
