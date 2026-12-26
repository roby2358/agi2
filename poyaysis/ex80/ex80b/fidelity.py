"""Test the simulation's relationships on identical prefixes and free draws."""

import json
import numpy as np
from scipy.special import logsumexp
from engine import ROOT, NAMES, Engine
from semantic import Daughter, PAIRS, THEMES, READ, CUE, stimuli
from descriptor_alignment import rotations
from latent import contexts
from estimates import report
from selection import selection, repetition


def cuegrid(m, n):
    return stimuli(m, n)[:, 0, 0].copy()


def window(z):
    return z.reshape(len(z), 2, 3).mean(2)


def mass(lp, target):
    return window(logsumexp(lp[:, READ][:, :, target], axis=-1))


def association(m, sim):
    base = cuegrid(m, 96)
    neutral = sim.forward(base)[0]
    rows = []
    for pair in PAIRS:
        changes = []
        for own, other in (pair, pair[::-1]):
            ids = base.copy()
            ids[:, CUE] = m.id[own[0]]
            lp = sim.forward(ids)[0]
            changes.append(
                [
                    mass(lp, m.encode(group[1:])) - mass(neutral, m.encode(group[1:]))
                    for group in (own, other)
                ]
            )
        a, b = np.mean(changes, 0)
        rows.append(dict(attraction=a, exclusion=-b, contrast=2 * (a - b)))
    return report(rows)


def alignment(m, sim):
    # For absent targets the pointer contributes no mass. Changing the
    # output vectors adds h @ delta to log odds up to a common normalizer.
    variants = list(rotations(m))
    delta = np.stack([(r - m.unembed).numpy() for _, r in variants])
    base = cuegrid(m, 24)
    cells = []
    try:
        for embed, _ in variants:
            sim.embeddings(embed.numpy())
            groups = []
            for pair in PAIRS:
                ids = np.repeat(base, 2, axis=0)
                ids[:, CUE] = np.tile(m.encode(pair[0][0] + pair[1][0]), len(base))
                targets = m.encode(pair[0][1:] + pair[1][1:])
                lp, h = sim.forward(ids)
                z = lp[:, None, READ, :][:, :, :, targets] + np.einsum(
                    "btd,skd->bstk", h[:, READ], delta[:, targets]
                )
                odds = logsumexp(z[..., :3], axis=-1) - logsumexp(z[..., 3:], axis=-1)
                groups.append(
                    (odds[::2] - odds[1::2]).reshape(len(base), 11, 2, 3).mean(-1)
                )
            cells.append(groups)
    finally:
        sim.embeddings(m.embed.numpy())
    matrix = np.array(cells).transpose(1, 2, 0, 3, 4)
    same = np.eye(11, dtype=bool)
    a = matrix[:, :, same].mean(2)
    b = matrix[:, :, ~same].mean(2)
    return report([dict(aligned=x, broken=y, gap=x - y) for x, y in zip(a, b)])


def pointed(base, cues):
    ids = np.repeat(base, len(cues), axis=0)
    ids[:, CUE] = np.tile(cues, len(base))
    return ids


def centered(x):
    return x - x.mean(1, keepdims=True)


def interventions(m, sim):
    # Two fit cues, a distinct test cue, and one unseen target per group.
    cues = np.array([m.encode(s) for s in THEMES])
    train = contexts(m, 48, 8192).numpy()
    test = contexts(m, 32, 8193).numpy()
    rows = []
    for at in [13, 20]:
        fit = pointed(train[:, : at + 1], cues[:, :2].flatten())
        h = sim.patch(fit, None)[0].reshape(len(train), 12, 2, 128).mean(2)
        direction = centered(h).mean(0)
        norms = np.linalg.norm(direction, axis=1, keepdims=True)
        unit = direction / norms
        actual = pointed(test[:, : at + 1], cues[:, 2])
        neutral = np.repeat(test[:, : at + 1], 12, axis=0)
        dev = centered(sim.patch(actual, None)[0].reshape(len(test), 12, 128))

        def score(ids, edit):
            lp = sim.patch(ids, edit.reshape(-1, 128))[1][:, cues[:, 3]].reshape(
                len(test), 12, 12
            )
            return (
                np.diagonal(lp - lp.mean(2, keepdims=True), axis1=1, axis2=2) * 12 / 11
            )

        zero = np.zeros_like(dev)
        raw = score(actual, zero)
        base = score(neutral, zero)
        result = {}
        for label, u in [("matched", unit), ("wrong", np.roll(unit, 1, axis=0))]:
            transferred = score(neutral, np.broadcast_to(u * norms, dev.shape)) - base
            removed = raw - score(actual, -(dev * u).sum(2, keepdims=True) * u)
            result["transfer_" + label] = transferred
            result["removal_" + label] = removed
        rows.append(result)
    return report(
        [
            {k: np.stack([row[k][:, i] for row in rows], 1) for k in rows[0]}
            for i in range(12)
        ]
    )


def main():
    m = Daughter.load("../ex76")
    results = {}
    for name in NAMES:
        sim = Engine(name)
        results[name] = {}
        for fn in [association, interventions, alignment, selection, repetition]:
            r = fn(m, sim)
            results[name][fn.__name__] = r
            print(name, fn.__name__, {k: v["mean"] for k, v in r.items()}, flush=True)
        (ROOT / "build" / f"{name}.json").write_text(json.dumps(results[name]))
    (ROOT / "results.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
