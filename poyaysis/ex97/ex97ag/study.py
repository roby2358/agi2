"""Which token features identify Whitman's next line?"""

import json
from pathlib import Path

import numpy as np

from corpus import SPECIAL, V, encode, split
from lexical import tokenizer
from model import load, unit


def lines(poems, tok):
    ids, groups, positions = [], [], []
    for group, poem in enumerate(poems):
        for pos, text in enumerate(poem.splitlines()):
            row = [i for i in encode(tok, text) if i > len(SPECIAL)]
            if row:
                ids.append(row)
                groups.append(group)
                positions.append(pos)
    return ids, np.asarray(groups), np.asarray(positions)


def neighbors(groups, positions):
    return np.flatnonzero((np.diff(groups) == 0) & (np.diff(positions) == 1))


def trials(groups, positions):
    # Both types of distractor must themselves be true continuation lines.
    starts = neighbors(groups, positions)
    ends = starts + 1
    for i in starts:
        same = groups[ends] == groups[i]
        distant = abs(positions[ends] - positions[i]) >= 3
        if np.any(same & distant) and np.any(~same):
            yield i, ends[same & distant], ends[~same]


def pooled(rows, topics):
    return unit(np.array([topics[row].sum(axis=0) for row in rows]))


def features(train, held, topics):
    rows, groups, positions = train
    starts = neighbors(groups, positions)
    vectors = pooled(rows, topics)
    # A single directed cross-moment with global topic frequency subtracted.
    x, y = vectors[starts], vectors[starts + 1]
    relation = (x - x.mean(0)).T @ (y - y.mean(0))
    content = pooled(held, topics)
    bags = np.array([np.bincount(row, minlength=V) for row in held], dtype=float)
    overlap = unit(bags)
    first = np.array([row[0] for row in held])
    return {
        "same_first": (first[:, None] == first).astype(float),
        "bag": overlap @ overlap.T,
        "topic": content @ content.T,
        "directed": (content @ relation) @ content.T,
    }


def credit(margin):
    return np.where(abs(margin) < 1e-7, 0.5, margin > 0)


def summarize(games, groups, scores):
    # Weight each poem equally, and each eligible cue equally within a poem.
    cue_groups = groups[[i for i, _, _ in games]]
    poems = np.unique(cue_groups)
    bootstrap = np.random.default_rng(9702).integers(
        len(poems), size=(5000, len(poems))
    )
    result = {}
    for name, matrix in scores.items():
        rates = np.array(
            [
                [
                    credit(matrix[i, i + 1] - matrix[i, d]).mean()
                    for d in (within, across)
                ]
                + [credit(matrix[i, i + 1] - matrix[i + 1, i])]
                for i, within, across in games
            ]
        )
        means = np.array([rates[cue_groups == p].mean(0) for p in poems])
        result[name] = dict(
            macro=means.mean(0).tolist(),
            interval=np.quantile(
                means[bootstrap].mean(1), [0.025, 0.975], axis=0
            ).T.tolist(),
            micro=rates.mean(0).tolist(),
        )
    return dict(
        cues=len(games),
        poems=len(poems),
        order=["within", "across", "reversed"],
        metrics=result,
    )


def disjoint_games(games, rows):
    separate = [set(row) for row in rows]
    for i, within, across in games:
        if not separate[i].isdisjoint(separate[i + 1]):
            continue
        allow = np.array([separate[i].isdisjoint(row) for row in separate])
        w, a = within[allow[within]], across[allow[across]]
        if len(w) and len(a):
            yield (i, w, a)


def main():
    tok = tokenizer()
    train, held = [lines(data, tok) for data in split()]
    rows, groups, positions = held
    games = list(trials(groups, positions))
    topics = load("loop")["topics"].astype(float)
    scores = features(train, rows, topics)
    result = summarize(games, groups, scores)
    result["eligible_without_shared_tokens"] = sum(
        set(rows[i]).isdisjoint(rows[i + 1]) for i, _, _ in games
    )
    no_repeats = list(disjoint_games(games, rows))
    result["disjoint"] = summarize(no_repeats, groups, scores)
    Path("results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    main()
