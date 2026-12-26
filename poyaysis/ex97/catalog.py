"""Keep a line frame while retiring the images already used in its slots."""

from collections import Counter
from functools import lru_cache
import re
import numpy as np
from corpus import normalize, split, words
from model import distribution, T
from ex97e.bridge import Whitman, compile_maps, replace

FRAMES = {
    "/catalog": (re.compile(r"(?=\bthe ([a-z]+) ([a-z]+ing)\b)"), ""),
    "/catalog-of": (re.compile(r"(?=\bthe ([a-z]+) of the ([a-z]+)\b)"), "of the "),
}


def correspondence(descriptors, left, right, counts):
    """Compile first-slot recognition and second-slot expression from paired counts."""
    x, y = descriptors[left], descriptors[right]
    u, _, vh = np.linalg.svd(x.T @ counts @ y, full_matrices=False)
    return (x @ u) @ (y @ vh.T).T


@lru_cache(maxsize=1)
def compiled():
    train, _ = split()
    engine = Whitman()
    model = replace(engine.model, compile_maps(engine, train)[0]["future"])
    # Prefer words independently witnessed at the end of a definite phrase.
    ends = Counter(re.findall(r"\bthe ([a-z]+)[,.!?\n]", "\n".join(train)))
    return train, engine, model, ends


NON_ACTIONS = set(
    "thing nothing everything something morning evening spring king being lightning swing".split()
)


class Catalog:
    def __init__(self, command="/catalog"):
        train, e, self.model, ends = compiled()
        self.codec = e.codec
        ids = e.codec.ids
        pattern, self.link = FRAMES[command]
        pairs = Counter()
        for poem in train:
            for a, b in pattern.findall(poem):
                if (
                    a not in ids
                    or b not in ids
                    or not (e.content[ids[a]] and e.content[ids[b]])
                ):
                    continue
                if not ends[a]:
                    continue
                if self.link and not ends[b]:
                    continue
                if not self.link and (len(b) < 5 or b in NON_ACTIONS):
                    continue
                pairs[ids[a], ids[b]] += 1
        self.left, self.right = [np.array(sorted(set(col))) for col in zip(*pairs)]
        self.counts = np.array([[pairs[a, b] for b in self.right] for a in self.left])
        self.affinity = correspondence(e.desc, self.left, self.right, self.counts)

    def scores(self, history, choices):
        p, _ = distribution(np.array([history[-T:]]), self.model, True, True)
        return np.log(np.maximum(p[0, 0, choices], 1e-30))

    @staticmethod
    def choose(scores, legal, rng):
        return int(
            np.argmax(np.where(legal, scores + rng.gumbel(size=len(scores)), -np.inf))
        )

    def draw(self, opening, rng, lines=6):
        opening = normalize(opening).rstrip(",.!?")
        if not opening:
            raise ValueError("Try /catalog i hear the")
        if opening.split()[-1] != "the":
            opening += " the"
        try:
            prefix = self.codec.encode(opening)
        except ValueError as exc:
            raise ValueError(
                "Opening outside the catalog vocabulary. Try i hear the."
            ) from exc
        middle = self.codec.encode(self.link)
        history = [0]
        labels = self.codec.labels
        used = {self.codec.ids[w] for w in words(opening) if w in self.codec.ids}
        verse = []
        for i in range(lines):
            history.extend(prefix)
            # Exclude previously seen pairs as well as both slots of earlier lines.
            available = (self.counts == 0) & (self.left[:, None] != self.right)
            available &= ~np.isin(self.left, list(used))[:, None]
            available &= ~np.isin(self.right, list(used))
            if not available.any():
                raise ValueError("No unused slot pair remains.")
            first = self.scores(history, self.left) + np.log1p(self.counts.sum(1))
            a = self.choose(first, available.any(1), rng)
            x = self.left[a]
            history.extend([x, *middle])
            second = self.scores(history, self.right) + 5 * self.affinity[a]
            b = self.choose(second, available[a], rng)
            y = self.right[b]
            used.update([x, y])
            history.extend([y, self.codec.ids[","], self.codec.ids["\n"]])
            verse.append(
                f"{opening} {labels[x]} {self.link}{labels[y]}"
                + ("." if i == lines - 1 else ",")
            )
        return "\n".join(verse)
