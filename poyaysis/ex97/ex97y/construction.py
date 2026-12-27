"""An external event read and conditional vocabulary vote for Whitman's D loop."""

import re
from dataclasses import dataclass, field

import numpy as np
from scipy.special import softmax

from pathlib import Path
from ex97b.dual import Dual, STOP, unit
from model import T, vote_logits

BUILD = Path(__file__).resolve().parent / "build"

# A deliberately small grammar. Recall requests never create records.
CLAUSE = re.compile(
    r"\b(?:the ([a-z]+)|(i|we|you|he|she|they)) "
    r"(?:(?:would )?remember\b|(?:could )?([a-z]+) the ([a-z]+)\b)"
)


@dataclass
class Memory:
    events: dict = field(default_factory=dict)
    active: str | None = None

    def scan(self, text, writer):
        state = Memory(self.events.copy(), self.active)
        for match in CLAUSE.finditer(text.lower()):
            noun, pronoun, verb, obj = match.groups()
            actor = noun or pronoun
            if verb in STOP:
                continue
            state.active = actor if actor in writer.people else None
            if verb and state.active:
                if verb not in writer.codec.ids or obj not in writer.codec.ids:
                    state.active = None
                    continue
                state.events[actor] = state.events.get(actor, frozenset()) | {
                    (verb, obj)
                }
        return state


def condition(p, shift, roles):
    """Hold singleton probabilities fixed and conserve each pooled group's mass."""
    mask = roles < 8
    g = roles[mask]
    w = p[mask] * np.exp(shift[mask])
    old = np.bincount(g, weights=p[mask], minlength=8)
    new = np.bincount(g, weights=w, minlength=8)
    out = p.copy()
    out[mask] = w * np.divide(old, new, out=np.zeros_like(old), where=new > 0)[g]
    return out


class Writer(Dual):
    def __init__(self):
        super().__init__()
        with np.load(BUILD / "memory.npz") as data:
            self.roles = data["roles"]
            self.keys = data["keys"]
            self.queries = data["queries"]
            self.people = {self.codec.labels[i] for i in data["participants"]}
        self.topic = unit(self.model["embed"][:, 80:104].astype(float))

    def encode(self, text):
        try:
            return [0] + self.codec.encode(text.lower().strip())
        except ValueError as e:
            raise ValueError(
                "Unknown word in the memory vocabulary. Try i hear the birds."
            ) from e

    def read(self, state):
        if state.active not in state.events:
            return {}, np.zeros(24)
        names = list(state.events)
        ids = self.codec.ids
        q = self.queries[ids[state.active]]
        weights = softmax(self.keys[[ids[n] for n in names]] @ q / np.sqrt(q.size))
        values = []
        for n in names:
            actions = sorted({ids[v] for v, _ in state.events[n]})
            values.append(self.topic[actions].mean(0))
        return dict(zip(names, weights)), weights @ np.asarray(values)

    def votes(self, ids, state):
        h = np.asarray(ids[-T:], int)
        z, c, _ = vote_logits(h[None, :], self.model, True, True)
        joint = softmax(np.r_[z[0, 0], c[0, 0]].astype(float))
        vocab = joint[: -len(h)]
        copy = np.zeros_like(vocab)
        np.add.at(copy, h, joint[len(vocab) :])
        weights, event = self.read(state)
        cues = list(dict.fromkeys(i for i in h[-24:] if self.content[i]))
        context = self.topic[cues].mean(0) if cues else np.zeros(24)
        shift = self.topic @ (0.5 * context + 2 * event)
        return vocab, copy, shift, weights

    def predict(self, ids, state):
        vocab, copy, shift, _ = self.votes(ids, state)
        return condition(vocab, shift, self.roles) + copy

    def draw(self, text, state, rng, length):
        ids = self.encode(text)
        for _ in range(length):
            current = state.scan(self.codec.decode(ids), self)
            p = self.predict(ids, current)
            ids.append(
                int(np.argmax(np.log(np.maximum(p, 1e-100)) + rng.gumbel(size=len(p))))
            )
        return self.codec.decode(ids)

    def inspect(self, text, state):
        current = state.scan(text, self)
        v, c, s, weights = self.votes(self.encode(text), current)
        p = v + c
        q = condition(v, s, self.roles) + c
        drift = abs(np.bincount(self.roles, weights=q - p)).max()
        print(
            "+ Event read",
            " ".join(f"{n} {w:.1%}" for n, w in weights.items()) or "abstained",
        )
        print(f"+ Copy {c.sum():.2%} · maximum group drift {drift:.2g}")
        for i in np.argsort(p - q)[:5]:
            if q[i] > p[i]:
                print(f"+ {self.codec.labels[i]} {p[i]:.3%} → {q[i]:.3%}")
