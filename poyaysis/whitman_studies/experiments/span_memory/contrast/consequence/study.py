"""Two identical demonstration streams with opposite governing slots."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from experiments.grounding.parts import BUILD
from model import Model

from ..heads import Dual, Frames

ROOT = Path(__file__).parent
DELAYS = (0, 4, 16)
SEEDS = 64


def record(ids, i, j, event):
    return [ids[0], ids[3 + i], ids[1], ids[11 + j], ids[2], ids[19 + event]]


def construction(ids, world):
    return np.array(
        [
            record(ids, i, j, (i, j)[world] % 2)
            for i, j in product(range(8), repeat=2)
            if i // 2 != j // 2
        ]
    )


def read(mem, ids, i, j):
    # Equal contributions from both cues. No information about the active slot.
    query = mem.features[ids[3 + i]] + mem.features[ids[11 + j]]
    recalled = mem.state @ query
    recalled /= np.linalg.norm(recalled, axis=1, keepdims=True).clip(1e-12)
    scores = recalled @ mem.features.T
    scores[:, 0] = -np.inf
    return scores


def evaluate_world(mem, ids, world):
    rows = []
    attention = []
    for g in range(0, 8, 2):
        for key in (g, g + 1):
            mem.reset()
            clause = record(ids, key, key, key % 2)
            for token in clause[:-1]:
                mem.write(token)
            weights = mem.attention(clause[-1])
            attention.append(weights[:, (3, 1)[world]])
        for order in [(g, g + 1), (g + 1, g)]:
            mem.reset()
            for key in order:
                for token in record(ids, key, key, key % 2):
                    mem.write(token)
            previous = 0
            for delay in DELAYS:
                for token in ids[21 + previous : 21 + delay]:
                    mem.write(token)
                previous = delay
                for i, j in [(g, g + 1), (g + 1, g)]:
                    scores = read(mem, ids, i, j)
                    good = (i, j)[world] % 2
                    target = scores[:, ids[19 + good]]
                    rival = scores[:, ids[20 - good]]
                    rank = 1 + (scores > target[:, None]).sum(1)
                    rows.append([target > rival, rank <= 32, rank == 1])
    # group, order, delay, query, metric, writer
    return np.mean(attention, axis=0), np.asarray(rows).reshape(
        4, 2, len(DELAYS), 2, 3, -1
    )


def summarize(weights, scores):
    # seed, world, group, order, delay, query, metric, writer
    report = {}
    for m, name in enumerate(Dual.modes):
        stats = {"active_mass": float(weights[:, :, m].mean()), "delays": {}}
        for k, delay in enumerate(DELAYS):
            selected = scores[:, :, :, :, k, :, :, m]
            correct = selected[..., 0]
            reversal = correct.all(axis=1)
            complete = reversal.all(axis=(2, 3))
            stats["delays"][delay] = {
                "correct": int(correct.sum()),
                "by_world": correct.sum(axis=(0, 2, 3, 4)).tolist(),
                "reversal": int(reversal.sum()),
                "complete": int(complete.sum()),
                "top32": int(selected[..., 1].sum()),
                "top1": int(selected[..., 2].sum()),
            }
        report[name] = stats
        print(
            name,
            round(stats["active_mass"], 3),
            [
                (d["correct"], d["reversal"], d["complete"], d["top32"], d["top1"])
                for d in stats["delays"].values()
            ],
        )
    return report


def run():
    with np.load(BUILD / "weights.npz") as data:
        bank = dict(data)
    model = Model(bank)
    report = {}
    for shuffled in (False, True):
        rng = np.random.default_rng(97)
        noise = np.random.default_rng(107)
        weights = []
        scores = []
        for _ in range(SEEDS):
            ids = rng.choice(np.arange(1, len(model.terms)), 37, replace=False)
            for world in (0, 1):
                rows = construction(ids, world)
                if shuffled:
                    noise.shuffle(rows[:, -1])
                mem = Dual(model, bank, Frames(rows))
                w, s = evaluate_world(mem, ids, world)
                weights.append(w)
                scores.append(s)
        scores = np.array(scores).reshape(SEEDS, 2, *scores[0].shape)
        report["shuffled" if shuffled else "balanced"] = summarize(
            np.array(weights).reshape(SEEDS, 2, -1), scores
        )
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
