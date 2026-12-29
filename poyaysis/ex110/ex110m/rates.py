"""Causal attention gate with a fixed log-retention budget."""

import json
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from study import encode, train, unit, terms
from ex110k.windows import summarize
from ex110l.relay import Relay, V, run

ROOT = Path(__file__).parent
NAMES = ("break", "reinforce", "random", "delayed")


# Compare a new key to a query formed strictly before its arrival.
def align(row):
    v = V[row]
    sums = np.vstack((np.zeros(V.shape[1]), v.cumsum(0)))
    return np.sum(unit(sums[8:-1] - sums[:-9]) * unit(v[8:]), axis=1)


@lru_cache(None)
def limits(known=False):
    values = np.concatenate(
        [align(row)[8:] for row in encode(train, terms) if len(row) > 16]
    )
    if known:
        tokens = np.concatenate(
            [row[16:] for row in encode(train, terms) if len(row) > 16]
        )
        values = values[tokens != 0]
    return np.quantile(values, [0.25, 0.75])


class Adaptive(Relay):
    def __init__(self, prompt, name, m, depart):
        super().__init__(prompt[:16], name, m, depart)
        self.prev = 0.0
        for y in prompt[8:16]:
            self.prev += V[y]
        self.last = float(unit(V[prompt[7:15]].sum(0)) @ unit(V[prompt[15]]))
        self.low, self.high = limits(name.startswith("known"))
        # Per-prefix stable random permutation independent of the output sampler.
        self.rng = np.random.default_rng([110, *map(int, prompt[:16])])
        self.flags = []
        for y in prompt[16:]:
            self.advance(y)

    def advance(self, y):
        pos = (len(self.ids) - 16) % 12
        if pos == 0:
            self.left = 3
            self.permutation = self.rng.permutation(12)
        score = float(unit(self.prev) @ unit(V[y]))
        if self.name == "random":
            want = self.permutation[pos] < 3
        elif self.name == "known_break":
            want = bool(y) and score <= self.low
        elif self.name in ("reinforce", "known_reinforce"):
            want = score >= self.high
        elif self.name == "delayed":
            want = self.last <= self.low
        else:
            want = score <= self.low
        fast = bool(self.left and (want or self.left == 12 - pos))
        self.flags.append(fast)
        self.left -= int(fast)
        self.last = score
        self.prev += V[y] - V[self.ids[-8]]
        self.ids.append(y)
        # 3*3.25 + 9*0.25 = 12 nominal updates.
        keep = 2 ** (-(3.25 if fast else 0.25) / 64)
        self.s = keep * self.s + (1 - keep) * V[y]
        return y, self.s


def experiment(name):
    return run(name, Adaptive)


def batch(names):
    with get_context("fork").Pool(len(names)) as pool:
        return dict(zip(names, pool.map(experiment, names)))


def save(raw):
    prev = json.loads((ROOT.parent / "ex110l" / "paired.json").read_text())
    records = {"constant": prev["medium"], **raw}
    results = summarize(records, reference="constant")

    def paired(name, ref):
        a, b = records[name], records[ref]
        x, y = np.array(a["losses"]), np.array(b["losses"])
        np.testing.assert_array_equal(x[:, :2], y[:, :2])
        ix = np.random.default_rng(110).integers(len(x), size=(10000, len(x)))
        loss = (x[:, 2] - y[:, 2])[ix].sum(1) / x[ix, 1].sum(1)

        def late(item):
            margins = np.array(item["pairs"])[:, -1]
            return (margins > 1e-10) + 0.5 * (abs(margins) <= 1e-10)

        d = (late(a) - late(b)).reshape(-1, 4).mean(1)
        boot = np.random.default_rng(110).choice(d, (10000, len(d))).mean(1)
        return dict(
            bits=np.percentile(loss, [2.5, 97.5]).round(5).tolist(),
            late=np.percentile(boot, [2.5, 97.5]).round(5).tolist(),
        )

    for name, item in results.items():
        item.pop("late_vs_16")
        item["paired_intervals"] = {r: paired(name, r) for r in ("constant", "random")}
        print(name, item, flush=True)
    for file, obj in [("paired", raw), ("results", results)]:
        (ROOT / (file + ".json")).write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    save(batch((*NAMES, "known_break", "known_reinforce")))
