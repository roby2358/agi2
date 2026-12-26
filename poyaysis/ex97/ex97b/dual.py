"""Two anchored semantic queries over D's causal history."""

import sys
from pathlib import Path
import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex97a"))
from streams import load, words
from compare import model_for
from corpus import normalize
from model import distribution, T

STOP = set(
    """a an the and or but if for as of to in at on by with from into out up down over under through about before after between without upon than that this these those which what where when how why who whom whose here there then now i me my mine we our us you your yours he his him she her hers it its they them their thou thee thy thine ye is are be been being am was were do does did have has had will would shall should may might can could must all each some any so such too more most no nor not only yet also very still again ever o oh""".split()
)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


MIN_COSINE = 0.5


class Dual:
    def __init__(self):
        self.abstain = False
        self.codec = load("D")
        self.model = model_for("D")
        self.parts = [set(words(s)) for s in self.codec.labels]
        self.content = np.array(
            [bool(i and part - STOP) for i, part in enumerate(self.parts)]
        )
        raw = self.model["embed"][:, 80:104].astype(float)
        self.desc = unit(raw - raw[self.content].mean(0))

    def setup(self, cues):
        if len(cues) > 2 or len(set(cues)) != len(cues):
            raise ValueError("Use one or two distinct themes.")
        for w in cues:
            if w not in self.codec.ids or words(w) != [w] or w in STOP:
                raise ValueError(f"Choose a content word in D instead of {w}.")
        anchors = self.desc[[self.codec.ids[w] for w in cues]]
        eligible = self.content & np.array(
            [part.isdisjoint(cues) for part in self.parts]
        )
        return anchors, eligible

    def evidence(self, anchors, keys):
        # Keep the original cue as the reference across all passes.
        if self.abstain:
            return anchors @ keys.T >= MIN_COSINE
        return np.ones((len(anchors), len(keys)), dtype=bool)

    def queries(self, history, anchors, passes):
        keys = self.desc[history]
        allowed = self.evidence(anchors, keys)
        active = allowed.any(axis=1)
        if not active.any() or not passes:
            return anchors
        q = anchors.copy()
        for _ in range(passes):
            scores = np.where(allowed[active], 5 * (q[active] @ keys.T), -np.inf)
            q[active] = unit(anchors[active] + 0.7 * (softmax(scores, axis=1) @ keys))
        return q

    def adjust(self, p, ids, setup, mode, passes):
        anchors, eligible = setup
        if not len(anchors):
            return p
        past = np.asarray(ids[-T:-1], dtype=int)
        q = self.queries(past[self.content[past]], anchors, passes)
        return self.readout(p, ids, q, eligible, mode)

    def readout(self, p, ids, q, eligible, mode):
        match = np.maximum(0, q @ self.desc.T)
        score = match.mean(0) if mode == "sum" else match.prod(0)
        # Equalize nominal strength across the two ways of combining queries.
        scale = score[eligible].std()
        if scale < 1e-9:
            return p
        active = eligible.copy()
        active[ids[-24:]] = False
        if not active.any():
            return p
        result = p.copy()
        mass = p[active]
        boosted = mass * np.exp(np.minimum(4, score[active] / scale))
        if boosted.sum():
            result[active] = boosted * (mass.sum() / boosted.sum())
        return result

    def generate(self, text, cues, mode, passes, seed, length):
        prompt = normalize(text)
        if not prompt:
            raise ValueError("Enter a prompt.")
        try:
            ids = [0] + self.codec.encode(prompt)
        except ValueError:
            raise ValueError("Prompt outside D's vocabulary. Try i see the.") from None
        start = len(ids)
        rng = np.random.default_rng(seed)
        setup = self.setup(cues)
        for _ in range(length):
            p = distribution(np.array([ids[-T:]]), self.model, True, True)[0][0, 0]
            prob = self.adjust(p, ids, setup, mode, passes)
            ids.append(
                int(np.argmax(np.log(prob + 1e-35) + rng.gumbel(size=len(prob))))
            )
        return self.codec.decode(ids), self.codec.decode(ids[start:])
