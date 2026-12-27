"""Estimate paired effects without counting a repeated character as a rhyme."""

import json
from pathlib import Path

import numpy as np
from pypinyin import Style, lazy_pinyin

VOCAB = json.loads(Path("../../ex76/config.json").read_text())["vocab"]
LETTER = np.array([c.isalpha() for c in VOCAB])


def codes(c):
    if not c.isalpha():
        return "", "", ""
    initial = lazy_pinyin(c, style=Style.INITIALS)[0]
    final = lazy_pinyin(c, style=Style.FINALS)[0]
    syllable = lazy_pinyin(c, style=Style.TONE3, neutral_tone_with_five=True)[0]
    if final == "i" and initial in ("zh", "ch", "sh", "r"):
        final = "i-retroflex"
    if final == "i" and initial in ("z", "c", "s"):
        final = "i-dental"
    return initial, final, syllable[-1]


INITIAL, FINAL, TONE = np.array([codes(c) for c in VOCAB]).T
SOUND = FINAL[:, None] == FINAL
DISTINCT = LETTER[:, None] & LETTER & ~np.eye(len(VOCAB), dtype=bool)


def endings(seq):
    # Only closed clauses. Never cross a fresh start marker.
    prior = None
    pairs = []
    for a, b in zip(seq, seq[1:]):
        if LETTER[a] and not LETTER[b]:
            if prior is not None:
                pairs.append((prior, a))
            prior = a
        if b == 0:
            prior = None
    return np.array(pairs, dtype=int).reshape(-1, 2).T


def counts(a, b):
    d = DISTINCT[a, b]
    return int((d & SOUND[a, b]).sum()), int(d.sum())


def measure(seq):
    a, b = seq[:-1], seq[1:]
    valid = LETTER[a] & LETTER[b]
    diff = DISTINCT[a, b]
    yes, n = counts(a, b)
    # Conditional on occupying two letter slots with distinct characters,
    # every pair of occurrences is equally likely under permutation.
    letters = seq[LETTER[seq]]
    hit, total = counts(letters[:, None], letters)
    expected = n * hit / total if total else 0
    mid = LETTER[seq[1:-1]]
    onset = diff & (INITIAL[a] != "") & (INITIAL[b] != "")
    return dict(
        adjacent=(yes, n),
        shuffle=(expected, n),
        excess=(yes - expected, n),
        repeat=((valid & ~diff).sum(), valid.sum()),
        distance2=counts(seq[:-2][mid], seq[2:][mid]),
        endings=counts(*endings(seq)),
        initial=((onset & (INITIAL[a] == INITIAL[b])).sum(), onset.sum()),
        tone=((diff & (TONE[a] == TONE[b])).sum(), diff.sum()),
    )


def direct(seq, prob):
    # Prefix ending at seq[t] predicts seq[t+1]. Retain both counterfactual
    # distributions, including their different joint copy normalizers.
    anchors = seq[:-1]
    valid = DISTINCT[anchors]
    hit = valid & SOUND[anchors]
    p = prob[1:].astype(float)
    return np.stack(
        [(p * hit[:, None]).sum((0, 2)), (p * valid[:, None]).sum((0, 2))], 1
    )


def local_contrast(seq, prob):
    # Explanatory control only. Compare the current anchor with every other
    # alphabetic position in this sample, including future positions.
    anchors = seq[:-1]
    # For a candidate, the comparison anchor must differ from the candidate.
    valid = DISTINCT[anchors]
    same = SOUND[anchors] & valid
    others = valid.sum(0) - valid
    matches = same.sum(0) - same
    # Average over eligible comparison positions within this poem.
    expected = matches / np.maximum(others, 1)
    mask = valid & (others > 0)
    p = prob[1:].astype(float) * mask[:, None, :]
    return np.stack([(p * (same - expected)[:, None, :]).sum((0, 2)), p.sum((0, 2))], 1)


def compare(data, draws):
    def rates(x):
        return x[..., 0] / x[..., 1]

    a, b = rates(data.sum(0))
    boot = rates((draws @ data.reshape(len(data), 4)).reshape(-1, 2, 2))
    lo, hi = np.quantile(boot[:, 0] - boot[:, 1], [0.025, 0.975])
    return dict(
        intact=a,
        removed=b,
        difference=a - b,
        interval=[lo, hi],
        totals=data.sum(0).tolist(),
    )


def main():
    paths = np.load("build/paths.npy")
    probs = np.load("build/common.npy", mmap_mode="r")
    rng = np.random.default_rng(801302)
    draws = rng.multinomial(len(paths), np.full(len(paths), 1 / len(paths)), size=10000)
    rows = [[measure(s) for s in pair] for pair in paths]
    metrics = {k: np.array([[r[k] for r in pair] for pair in rows]) for k in rows[0][0]}
    metrics["direct"] = np.array([direct(seq[0], p) for seq, p in zip(paths, probs)])
    metrics["local_contrast"] = np.array(
        [local_contrast(seq[0], p) for seq, p in zip(paths, probs)]
    )
    stats = {k: compare(v, draws) for k, v in metrics.items()}
    for k, row in stats.items():
        print(
            k,
            np.round(
                np.array(
                    [row["intact"], row["removed"], row["difference"], *row["interval"]]
                )
                * 100,
                3,
            ),
            row["totals"],
        )
    samples = [["".join(VOCAB[i] for i in s) for s in pair] for pair in paths]
    out = dict(stats=stats, samples=samples, identical=sum(a == b for a, b in samples))
    Path("results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
