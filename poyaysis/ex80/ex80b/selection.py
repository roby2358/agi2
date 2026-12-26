"""Three distinct cues leave one unseen associate on each side."""

import numpy as np
from semantic import PAIRS, THEMES, stimuli
from estimates import report


def prompts(m, base, a, b):
    # Earliest cues vary, most recent one held fixed for accumulation.
    variants = {
        "neutral": (),
        "one": a[2],
        "two": a[1:3],
        "three": a[:3],
        "switch": a[:2] + b[2],
        "opposite": b[2],
        "repeat": a[2] * 3,
    }
    for label, text in variants.items():
        ids = base.copy()
        if text:
            ids[:, 12 - len(text) : 12] = m.encode(text)
        yield label, ids


def selection(m, sim):
    base = stimuli(m, 48)[:, 0, 0].copy()
    rows = []
    for pair in PAIRS:
        for a, b in (pair, pair[::-1]):
            controls = [m.id[t[3]] for t in THEMES if t not in pair]
            target = [m.id[a[3]], m.id[b[3]], *controls]
            result = {}
            for label, ids in prompts(m, base, a, b):
                lp = sim.forward(ids)[0][:, [14, 20]][:, :, target]
                own, rival = lp[:, :, 0], lp[:, :, 1]
                background = lp[:, :, 2:].mean(2)
                if label == "neutral":
                    x, y, z = own, rival, background
                    continue
                result[label + "_lift"] = own - x
                result[label + "_loss"] = y - rival
                result[label + "_specific"] = y - rival + background - z
                result[label + "_balance"] = own - x + y - rival
            result["accumulation"] = result["three_balance"] - result["one_balance"]
            result["switch_gain"] = result["three_balance"] - result["switch_balance"]
            result["lingering"] = result["switch_balance"] - result["opposite_balance"]
            rows.append(result)
    return report(rows)


def repetition(m, sim):
    base = stimuli(m, 32)[:, 0, 0].copy()
    rows = []
    for i, a in enumerate(THEMES):
        rng = np.random.default_rng(80820 + i)
        noise = rng.gumbel(size=(len(base), 32, 384))
        row = {}
        for label, text in [("varied", a[:3]), ("repeat", a[2] * 3)]:
            ids = base[:, :12].copy()
            ids[:, 9:12] = m.encode(text)
            seq = sim.generate(ids, noise)
            row[label + "_echo"] = (seq == m.id[a[2]]).mean(1)
            row[label + "_trigrams"] = np.array(
                [1 - len(set(zip(s, s[1:], s[2:]))) / 30 for s in seq]
            )
            row[label + "_triple"] = (
                ((seq[:, :-2] == seq[:, 1:-1]) & (seq[:, 1:-1] == seq[:, 2:]))
                .any(1)
                .astype(float)
            )
            row[label + "_companion"] = (seq == m.id[a[3]]).mean(1)
        for metric in ["echo", "trigrams", "triple", "companion"]:
            row["delta_" + metric] = row["repeat_" + metric] - row["varied_" + metric]
        rows.append(row)
    return report(rows)
