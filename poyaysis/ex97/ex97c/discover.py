"""Infer semantic directions from the current prefix alone."""

from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ex97b"))
from dual import Dual, unit, T, normalize, distribution, words

MODES = ("off", "mean", "independent", "split", "product")


def averages(keys, mode):
    if mode == "off" or not len(keys):
        return keys[:0]
    if mode == "mean" or len(keys) == 1:
        return unit(keys.mean(0, keepdims=True))
    # Break symmetry with the most separated pair in the observed prefix.
    sim = keys @ keys.T
    i, j = np.unravel_index(sim.argmin(), sim.shape)
    if sim[i, j] > 0.95:
        return unit(keys.mean(0, keepdims=True))
    q = keys[[i, j]]
    axis = 1 if mode == "independent" else 0
    for _ in range(3):
        weights = softmax(5 * (q @ keys.T), axis=axis)
        q = unit(weights @ keys)
    return q


class Discovery(Dual):
    def heads(self, ids, mode):
        past = np.asarray(ids[-T:-1], dtype=int)
        return averages(self.desc[past[self.content[past]]], mode)

    def labels(self, q):
        names = []
        for row in q:
            rank = np.argsort(-(self.desc @ row))
            names.append(
                [
                    self.codec.labels[i]
                    for i in rank
                    if self.content[i] and self.codec.labels[i].isalpha()
                ][:4]
            )
        return names

    def prompt(self, text):
        text = normalize(text)
        if not text:
            raise ValueError("Enter a prompt.")
        try:
            return [0] + self.codec.encode(text)
        except ValueError:
            raise ValueError(
                "Prompt outside D's vocabulary. Try the ship and the city."
            ) from None

    def steer(self, p, ids, q, mode):
        if not len(q):
            return p
        return self.readout(
            p, ids, q, self.content, "product" if mode == "product" else "sum"
        )

    def write(self, text, mode, seed, length):
        return self.observe(text, mode, seed, length, mode)

    def observe(self, text, mode, seed, length, observer):
        ids = self.prompt(text)
        start = len(ids)
        rng = np.random.default_rng(seed)
        track = []
        for step in range(length):
            q = self.heads(ids, mode)
            if step % 16 == 0:
                track.append(q if observer == mode else self.heads(ids, observer))
            p = distribution(np.array([ids[-T:]]), self.model, True, True)[0][0, 0]
            p = self.steer(p, ids, q, mode)
            ids.append(int(np.argmax(np.log(p + 1e-35) + rng.gumbel(size=len(p)))))
        track.append(self.heads(ids, observer))
        return self.codec.decode(ids), self.codec.decode(ids[start:]), track
