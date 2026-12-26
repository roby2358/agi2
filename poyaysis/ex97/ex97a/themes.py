"""Swap one cue in otherwise identical prefixes and score absent alternatives."""

import json
import numpy as np
from scipy.special import logsumexp
from streams import ROOT, load, split, segments
from compare import model_for
from model import distribution

PAIRS = [
    ("ship sailor ocean shore", "city streets houses crowd"),
    ("night moon stars darkness", "day sun dawn morning"),
    ("war soldiers battle army", "love mother child heart"),
    ("tree leaves woods forest", "song music voice singing"),
]


def contexts(codec, held):
    # Select consecutive pieces of held-out verse. No target word can
    # occur even as part of a merged phrase.
    from streams import words

    excluded = set(w for pair in PAIRS for theme in pair for w in theme.split())
    safe = {i for i, s in enumerate(codec.labels) if excluded.isdisjoint(words(s))}
    candidates = [
        ids[j : j + 17]
        for s in held
        for ids in segments(codec, s)
        for j in range(len(ids) - 16)
        if safe.issuperset(ids[j : j + 17])
    ]
    rng = np.random.default_rng(9711)
    idx = rng.choice(len(candidates), min(96, len(candidates)), replace=False)
    return np.array([[0] + candidates[i] for i in idx])


def probe(codec, model, base, pair):
    groups = np.array([[codec.ids[w] for w in theme.split()] for theme in pair])
    contrasts = []
    echo = []
    for cue in groups[:, 0]:
        x = base.copy()
        x[:, 5] = cue
        prob = distribution(x, model, True, False)[0][:, [5, 9, 17]]
        z = np.log(prob[:, :, groups[:, 1:]].astype(float))
        odds = logsumexp(z, axis=-1)
        contrasts.append(odds[:, :, 0] - odds[:, :, 1])
        echo.append(prob[:, 0, cue].mean())
    return (contrasts[0] - contrasts[1]).mean(0), float(np.mean(echo))


def main():
    codec = load("D")
    base = contexts(codec, split()[1])
    result = {"contexts": len(base), "pairs": PAIRS, "lags": [0, 4, 12]}
    for name in "DEF":
        model = model_for(name)
        scores, echo = zip(*(probe(codec, model, base, p) for p in PAIRS))
        result[name] = dict(
            mean=np.mean(scores, axis=0).tolist(),
            by_pair=np.array(scores).tolist(),
            echo=float(np.mean(echo)),
        )
        print(name, result[name])
    (ROOT / "themes.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
