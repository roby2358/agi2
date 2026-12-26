"""Causal semantic adjustment to the current query before final RMS normalization."""

from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ex97c"))
from discover import Discovery, T, words
from model import block, norm, split_scores, WIDE, START

MODES = ("off", "post", "mean", "dual", "gated", "matched")
SEM = slice(80, 104)


def decode(model, ids, state):
    return read(model, ids, norm(state))


def read(model, ids, h):
    scores = h[:, -1:] @ model["read"] + model["bias"]
    scores[..., START] = -np.inf
    copy = split_scores(h, *model["pointer"], WIDE)[:, -1:] - 8.0
    copy[..., ids == START] = -np.inf
    joint = softmax(np.concatenate([scores, copy], axis=-1), axis=-1)[0, 0]
    p = joint[: len(model["bias"])].copy()
    positions = joint[len(p) :]
    np.add.at(p, ids, positions)
    return p, float(positions.sum())


def tv(p, q):
    return float(np.abs(p - q).sum() / 2)


class Whitman(Discovery):
    def supported(self, ids, q):
        past = np.unique(ids[:-1])
        keys = self.desc[past[self.content[past]]]
        return (q @ keys.T >= 0.5).sum(1) >= 2

    def adjust(self, x, heads):
        if not len(heads):
            return x
        y = x.copy()
        sem = y[0, -1, SEM]
        sem += 0.5 * np.linalg.norm(sem) * heads.mean(0)
        return y

    def state(self, history):
        ids = np.asarray(history[-T:], dtype=int)
        x = self.model["embed"][ids[None, :]]
        for index in self.model["route"]:
            x, _ = block(x, self.model[str(index)])
        return ids, x

    def predict(self, history, mode):
        ids, x = self.state(history)
        p, mass = decode(self.model, ids, x)
        kind = {"off": "off", "mean": "mean"}.get(mode, "independent")
        q = self.heads(ids, kind)
        if mode in ("gated", "matched"):
            q = q[self.supported(ids, q)]
        clipped = False
        prob = p
        if len(q):
            if mode == "post":
                prob = self.steer(p, ids, q, "independent")
            else:
                edited, new_mass = decode(self.model, ids, self.adjust(x, q))
                if mode == "matched":
                    post = self.steer(
                        p, ids, self.heads(ids, "independent"), "independent"
                    )
                    distance = tv(post, p)
                    goal = tv(edited, p)
                    clipped = distance < goal
                    prob = p + min(1.0, goal / max(distance, 1e-30)) * (post - p)
                else:
                    prob, mass = edited, new_mass
        return (
            prob,
            dict(heads=len(q), tv=tv(prob, p), copy=mass, clipped=clipped),
            q,
            p,
        )

    def write(self, text, mode, seed, length):
        ids = self.prompt(text)
        start = len(ids)
        rng = np.random.default_rng(seed)
        stats = []
        for _ in range(length):
            p, s, _, _ = self.predict(ids, mode)
            stats.append(s)
            ids.append(int(np.argmax(np.log(p + 1e-35) + rng.gumbel(size=len(p)))))
        return self.codec.decode(ids), self.codec.decode(ids[start:]), stats
