"""Frozen-space attention trials. Only the evaluator sees target labels."""

import hashlib
import json
import sys
from itertools import islice
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split
from model import Model, cases

ROOT = Path(__file__).parent


class Study:
    def __init__(self, bank):
        self.model = Model(bank)
        e = bank["embedding"]
        unit = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        self.sim = (unit @ unit.T).astype(float)

        self.query = self.model.unit @ self.model.unit.T
        q, k = np.split(bank["embedding"] @ bank["bands"][:, -128:], 2, axis=1)
        features = np.column_stack((q, k))
        features /= np.linalg.norm(features, axis=1, keepdims=True).clip(1e-12)
        self.related = features @ features.T

    def signals(self, x):
        yield np.zeros(len(self.sim))
        past = x[-65:-1]
        a, b = past[:-1], past[1:]
        valid = (a != 0) & (b != 0) & (x[-1] != 0)
        a, b = a[valid], b[valid]
        zero = np.zeros(len(self.sim))
        if not len(a):
            for _ in range(10):
                yield zero
            return
        match = self.sim[x[-1], a]
        best = match.argmax()
        offset = self.sim[b[best]] - self.sim[a[best]]
        yield 2 * (self.sim[x[-1]] + offset)
        yield 2 * self.sim[b[best]]
        w = np.exp(6 * (match - match.max()))
        soft = (w / w.sum()) @ self.sim[b]
        yield 2 * soft
        average = self.sim[b].mean(0)
        yield 2 * average
        yield 8 * (soft - average)
        query = self.query[x[-1], a]
        weights = np.exp(6 * (query - query.max()))
        retrieved = (weights / weights.sum()) @ self.sim[b]
        yield 2 * retrieved
        affinity = self.related[x[-1], a]
        focus = np.exp(6 * (affinity - affinity.max()))
        projected = (focus / focus.sum()) @ self.related[b]
        yield 2 * projected
        # Supply a pair boundary by counting backwards from the cue.
        aligned = np.arange(len(valid))[::-1][valid] % 2 == 0
        if aligned.any():
            paired = focus[aligned] @ self.related[b[aligned]] / focus[aligned].sum()
        else:
            paired = zero
        yield 2 * paired
        contrast = paired - self.related[b[aligned]].mean(0) if aligned.any() else zero
        standardized = contrast / max(contrast.std(), 1e-6)
        yield np.clip(standardized, -3, 3)
        # Ask three existing addresses to agree on a unique source.
        keys = a[aligned]
        gate = 0.0
        if len(np.unique(keys)) >= 2:
            ranks = np.stack([match, query, affinity])[:, aligned]
            choices = ranks.argmax(axis=1)
            if np.all(choices == choices[0]) and (keys == keys[choices[0]]).sum() == 1:
                margin = np.partition(ranks, -2, axis=1)[:, -2:]
                gate = min(1.0, float(np.diff(margin, axis=1).min()) / 0.2)
        yield 2 * projected + gate * np.clip(standardized, -3, 3)

    def distributions(self, x, steps):
        p = self.model.predict(x)
        seen = np.unique(x)
        mass = 1 - p[seen].sum()
        for i, s in enumerate(self.signals(x)):
            if i in steps:
                out = p * np.exp(np.clip(s, -12, 12))
                out[seen] = 0
                out *= mass / out.sum()
                out[seen] = p[seen]
                assert abs(out.sum() - 1) < 1e-9 and out[0] == 0
                yield i, out
            if i == max(steps):
                break


def probe_details(study, steps):
    rows = (ROOT / "probes.txt").read_text().splitlines()
    names = study.model.index
    wins = {i: [] for i in steps}
    hits = {i: 0 for i in steps}
    diagnostics = []
    for line in rows:
        a, b, c, d, q, r, u, v = [names[w] for w in line.split()]
        assert len({a, b, c, d, q, r, u, v}) == 8
        # With two source pairs the centered signal in trial 9 is
        # proportional to the difference of the two partner profiles.
        m = study.related
        margins = [
            m[q, a] - m[q, c],
            m[r, c] - m[r, a],
            m[b, u] - m[b, v],
            m[d, v] - m[d, u],
        ]
        diagnostics.append(
            {
                "probe": line,
                "margins": margins,
                "partner_contrast": sum(margins[2:]),
                "signal_wins": 0,
                "ties": 0,
            }
        )
        for i in steps:
            wins[i].append(0)
        for swapped in [0, 1]:
            pairs = [[a, d], [c, b]] if swapped else [[a, b], [c, d]]
            for first, second in [pairs, pairs[::-1]]:
                for side, cue in enumerate([q, r]):
                    good, bad = (v, u) if side ^ swapped else (u, v)
                    x = np.array(first + second + [cue])
                    signal = next(islice(study.signals(x), 9, None))
                    diagnostics[-1]["signal_wins"] += int(signal[good] > signal[bad])
                    diagnostics[-1]["ties"] += int(signal[good] == signal[bad])
                    for i, p in study.distributions(x, steps):
                        wins[i][-1] += int(p[good] > p[bad])
                        hits[i] += int((p > p[good]).sum() < 32)
    return {
        i: {
            "wins": sum(wins[i]),
            "complete": wins[i].count(8),
            "top32": hits[i],
            "families": wins[i],
        }
        for i in steps
    }, diagnostics


def probes(study, steps):
    results, diagnostics = probe_details(study, steps)
    if 9 in steps:
        (ROOT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    return results


def run(path, mode):
    with np.load(MODEL) as data:
        bank = dict(data)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == bank["digest"]
    study = Study(bank)
    train, held = split(path)
    final = mode == "held"
    steps = list(range(11)) if final else [int(mode)]
    test = encode(held if final else train[: len(held)], bank["terms"])
    results = probes(study, steps)
    totals = {i: np.zeros(4) for i in steps}
    n = tail = 0
    eligible = ((x, y) for x, y in cases(test) if y not in x)
    for j, (x, y) in enumerate(eligible):
        if not final and j % 4:
            continue
        n += 1
        tail += int(y > 100)
        seen = np.unique(x)
        for i, p in study.distributions(x, steps):
            hit = (p > p[y]).sum() < 32
            loss = -np.log2(p[y] / (1 - p[seen].sum()))
            totals[i] += [loss, hit, hit * (y > 100), loss * (y > 100)]
    for i in steps:
        metrics = totals[i] / [n, n, tail, tail]
        results[i].update(zip(["bits", "access", "tail_access", "tail_bits"], metrics))
        print(
            i,
            n,
            tail,
            metrics.round(5),
            results[i]["wins"],
            results[i]["complete"],
            results[i]["top32"],
        )
        assert metrics[0] > 0
    name = "held" if final else f"trial{steps[0]:02}"
    (ROOT / (name + ".json")).write_text(
        json.dumps({"n": n, "tail": tail, "results": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
