"""Test successor retrieval with paired counterfactuals and frozen weights."""

import json
from pathlib import Path

import numpy as np

from data import Daughter, draw, torch


class Intervention(Daughter):
    def __init__(self, m, heads, pointer, copy):
        super().__init__(m.W, {"config": m.c, "vocab": m.vocab})
        self.copy = copy
        # Zero the projection rows producing the specified key half.
        for name, w in list(self.W.items()):
            if not name.endswith(".k"):
                continue
            cut = pointer if name == "pointer.k" else heads
            if cut is not None:
                self.W[name] = w.clone()
                self.W[name][64 * cut : 64 * (cut + 1)] = 0

    def _scores(self, x, name, index):
        if name == "pointer" and not self.copy:
            return x.new_full((len(x), x.size(1), x.size(1)), -torch.inf)
        return super()._scores(x, name, index)


ARMS = {
    "intact": (None, None, True),
    "no_previous": (0, 0, True),
    "no_copy": (None, None, False),
    "neither": (0, 0, False),
    "heads_cut": (0, None, True),
    "pointer_cut": (None, 0, True),
    "no_current": (1, 1, True),
}


def probes(m):
    # A B ... C D ... A and C B ... A D ... A. B and D never move.
    pool = [i for i, c in enumerate(m.vocab) if c.isalpha()]
    rng = np.random.default_rng(8150)
    ids = torch.tensor(
        np.stack([rng.choice(pool, 23, replace=False) for _ in range(1024)])
    )
    x = torch.cat([torch.zeros((len(ids), 1), dtype=torch.long), ids, ids[:, [3]]], 1)
    y = x.clone()
    y[:, [4, 14]] = x[:, [14, 4]]
    return x, y


def readout(m, ids):
    cache = {}
    p = m.forward(ids, cache)[:, -1].exp()
    selected = ids[:, [5, 15]]
    probs = p.gather(1, selected)
    hits = p.argmax(1)[:, None] == selected
    positions = torch.stack(
        [
            cache[f"layers.{l}.heads.{h}"][:, -1, [5, 15]]
            for l in range(2)
            for h in range(2)
        ]
        + [cache["copy"][:, -1, [5, 15]]],
        1,
    )
    return probs, hits, positions


def interval(values):
    x = np.asarray(values, dtype=float)
    draws = np.random.default_rng(8151).choice(x, (2000, len(x))).mean(1)
    return [float(x.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def induction(m, pair):
    samples = []
    for ids in pair:
        parts = [readout(m, batch) for batch in ids.split(64)]
        samples.append([torch.cat(items) for items in zip(*parts)])
    p, w, a = [torch.stack([u, v.flip(-1)], 1).double() for u, v in zip(*samples)]
    return {
        "target": float(p[:, :, 0].mean()),
        "control": float(p[:, :, 1].mean()),
        "gain": interval((p[:, :, 0] - p[:, :, 1]).mean(1)),
        "top1": w.mean((0, 1)).tolist(),
        "choice": interval(
            (
                (p[:, :, 0] > p[:, :, 1]).double() + 0.5 * (p[:, :, 0] == p[:, :, 1])
            ).mean(1)
        ),
        "position_mass": a.mean((0, 1)).tolist(),
    }


def fidelity(m, ids, ref):
    cache = {}
    p = m.forward(ids, cache).exp()
    delta = (p - ref).abs().sum(-1) / 2
    hits = p.argmax(-1) == ref.argmax(-1)
    return {
        "agreement": interval(hits.double().mean(1)),
        "tv": interval(delta.mean(1)),
        "copy": float(cache["copy"].sum(-1).mean()),
    }


class MatchedPointer(Intervention):
    """Remove the pointer's shifted key while retaining its total logit mass."""

    def _scores(self, x, name, index):
        s = super()._scores(x, name, index)
        if name != "pointer":
            return s
        # The rest of Daughter is intact, so use the same final hidden states.
        original = self.source._scores(x, name, index)
        return s + (
            original.logsumexp(-1, keepdim=True) - s.logsumexp(-1, keepdim=True)
        )

    def __init__(self, m):
        super().__init__(m, None, 0, True)
        self.source = m


def natural(ids):
    # A has exactly one earlier occurrence, with a distinct successor B.
    rows = []
    for i, row in enumerate(ids.tolist()):
        last = {}
        counts = {}
        for t, c in enumerate(row):
            if counts.get(c) == 1 and row[last[c] + 1] != c:
                b = row[last[c] + 1]
                if counts[b] == 1:
                    rows.append((i, t, b))
            last[c] = t
            counts[c] = counts.get(c, 0) + 1
    return torch.tensor(rows).T


def main():
    m = Daughter.load("../ex76")
    pair = probes(m)
    ids = torch.cat([draw(m, 8152 + i, 96) for i in range(2)])
    ref = m.forward(ids).exp()
    i, t, b = natural(ids)
    results = {}
    arms = {k: Intervention(m, *v) for k, v in ARMS.items()}
    arms["matched_pointer"] = MatchedPointer(m)
    for name, arm in arms.items():
        row = results[name] = {
            "induction": induction(arm, pair),
            "fidelity": fidelity(arm, ids, ref),
        }
        p = arm.forward(ids).exp()[i, t]
        row["natural"] = {
            "n": len(b),
            "top1": (p.argmax(1) == b).double().mean().item(),
            "prob": p[torch.arange(len(b)), b].mean().item(),
        }
        print(
            name, row["induction"]["choice"], row["fidelity"]["agreement"], flush=True
        )
    Path("induction.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
