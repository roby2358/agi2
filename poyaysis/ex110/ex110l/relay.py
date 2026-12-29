"""Word-conditioned updates in Whitman's embedding coordinates."""

from pathlib import Path
from multiprocessing import get_context
import json
import numpy as np
from study import E, idf, terms, train, encode, model, normalize, tilt, unit, word_map
from ex110k.windows import evaluate, summarize, ROWS

ROOT = Path(__file__).parent
V = E * idf[:, None]
V[0] = 0
NAMES = ("fast", "medium", "slow", "protected", "fitted", "protected_fit")


def fit():
    # Estimate the departing word from the current mean. The arrival is observed.
    gram = np.zeros((256, 256))
    cross = np.zeros_like(gram)
    for row in encode(train, terms):
        if len(row) <= 16:
            continue
        sums = np.vstack([np.zeros(256), np.cumsum(V[row], 0)])
        x = (sums[16:-1] - sums[:-17]) / 16
        gram += x.T @ x
        cross += x.T @ V[row[:-16]]
    return np.linalg.solve(gram + np.eye(256) * 0.1 * np.trace(gram) / 256, cross)


def update(s, token, name, depart):
    if name in ("fitted", "protected_fit"):
        return s + (V[token] - s @ depart) / 16
    alpha = 1 - 2 ** (-1 / {"fast": 8, "medium": 64, "slow": 256, "protected": 8}[name])
    return (1 - alpha) * s + alpha * V[token]


class Relay:
    def __init__(self, prompt, name, m, depart):
        self.name = name
        self.m = m
        self.depart = depart
        self.ids = list(prompt)
        self.s = V[self.ids[:16]].mean(0)
        self.anchor = normalize(self.s @ m)
        for y in self.ids[16:]:
            self.s = update(self.s, y, name, depart)

    def read(self):
        p = model.predict(self.ids)
        seen = np.zeros(len(p), bool)
        seen[self.ids[-257:]] = True
        r = normalize(self.s @ self.m)
        if self.name.startswith("protected"):
            r = (self.anchor + r) / 2
        return tilt(p, seen, r, 0.2)

    def advance(self, y):
        self.ids.append(y)
        self.s = update(self.s, y, self.name, self.depart)
        return y, self.s


def run(name, factory=Relay):
    m = word_map()
    depart = fit() if factory is Relay else None

    def teacher(row):
        if len(row) <= 260:
            return []
        engine = factory(row[:260], name, m, depart)
        losses = []
        for y in row[260:]:
            if y:
                losses.append(-np.log2(engine.read()[y]))
            engine.advance(y)
        return losses

    def generate(prompt, seed):
        rng = np.random.default_rng(seed)
        engine = factory(prompt, name, m, depart)
        for _ in range(320):
            p = engine.read()
            p[engine.ids[-8:]] *= 0.5
            top = np.argsort(-p, kind="stable")[:32]
            engine.advance(int(rng.choice(top, p=p[top] / p[top].sum())))
        return np.array(engine.ids[20:])

    return evaluate(name, runner=generate, teacher=teacher)


if __name__ == "__main__":
    with get_context("fork").Pool(6) as pool:
        raw = dict(zip(NAMES, pool.map(run, NAMES)))
    previous = json.loads((ROOT.parent / "ex110k" / "paired.json").read_text())
    results = summarize({k: previous[k] for k in ("base", "16", "fixed", "dual")} | raw)
    for file, obj in [("paired", raw), ("results", results)]:
        (ROOT / (file + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    print(results)
