"""Destination log loss. Shuffle cue assignments on construction poems only."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from corpus import encode, NL, split, V
from lexical import tokenizer

PRIOR = 8
RUNS = 32


def events(ids):
    for u, a, b, c in zip(ids, ids[1:], ids[2:], ids[3:]):
        if min(u, a, b, c) > NL:
            yield u, a, b, c


def examples(tok, poems):
    return np.asarray(
        [
            (i, *row)
            for i, poem in enumerate(poems)
            for row in events(encode(tok, poem))
        ],
        dtype=np.int64,
    ).T


def frequencies(rows, keys):
    groups = np.unique(rows, return_counts=True)
    labels, counts = groups
    positions = np.minimum(np.searchsorted(labels, keys), len(labels) - 1)
    return np.where(keys == labels[positions], counts[positions], 0)


def conditional(train_x, test_x, train_c, test_c, backoff):
    count = frequencies(train_x * V + train_c, test_x * V + test_c)
    total = frequencies(train_x, test_x)
    return (count + PRIOR * backoff) / (total + PRIOR)


def cue_shuffle(a, rng):
    groups = defaultdict(list)
    for i, token in enumerate(a):
        groups[token].append(i)
    indices = np.arange(len(a))
    for group in groups.values():
        indices[group] = rng.permutation(group)
    return indices


def measure(train, held, tok):
    _, u, a, _, c = train
    poems, v, x, b, y = held
    base = (np.bincount(c, minlength=V)[y] + 1) / (len(c) + V - 2)
    prior = conditional(a, x, c, y, base)

    def bits(cues):
        return -np.log2(conditional(cues * V + a, v * V + x, c, y, prior))

    left = -np.log2(prior)
    actual = bits(u)
    rng = np.random.default_rng(9706)
    shuffle = np.stack([bits(u[cue_shuffle(a, rng)]) for _ in range(RUNS)])

    def summary(mask):
        perm = shuffle[:, mask].mean(axis=1)
        return dict(
            n=int(mask.sum()),
            left=float(left[mask].mean()),
            conditional=float(actual[mask].mean()),
            shuffled=float(perm.mean()),
            shuffled_range=[float(perm.min()), float(perm.max())],
        )

    # u may end a longer word. Here a, b, c must each be a complete word.
    end = np.array([tok.id_to_token(i).endswith("</w>") for i in range(V)])
    word = end[v] & end[x] & end[b] & end[y]
    deltas = np.bincount(poems, weights=actual - left)
    seen = frequencies(u * V + a, v * V + x) > 0
    return dict(
        construction=len(a),
        held_poems=len(deltas),
        poems_improved=int((deltas < 0).sum()),
        overall=summary(np.ones(len(x), bool)),
        seen_prefix=summary(seen),
        four_endings=summary(word),
        other=summary(~word),
    )


if __name__ == "__main__":
    tok = tokenizer()
    data = measure(*(examples(tok, p) for p in split()), tok)
    report = json.dumps(data, indent=2, allow_nan=False)
    Path(__file__).with_name("results.json").write_text(report + "\n")
    print(report)
