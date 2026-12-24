"""Measure repetition and distinct related characters in sampled continuations."""

import json
from pathlib import Path

import numpy as np

from induction import ARMS, Daughter, Intervention, interval, torch

THEMES = (
    "春夏秋冬",
    "風雨雪霜",
    "花葉枝樹",
    "琴歌曲弦",
    "星月光燈",
    "衣袖絲繡",
    "山水江舟",
    "手眼髮耳",
)
STEMS = ("我記得", "我夢見", "你曾說", "我還有", "我愛那", "我又見")


def prompts(m):
    return torch.tensor(
        [
            [m.id[c] for c in "~" + stem + cue]
            for stem in STEMS
            for theme in THEMES
            for cue in theme
        ]
    )


def generate(m, seed):
    ids = prompts(m)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(48):
        p = m.forward(ids)[:, -1]
        p[:, 1] = -torch.inf
        token = torch.multinomial((p / 0.85).softmax(-1), 1, generator=rng)
        ids = torch.cat([ids, token], 1)
    return ids.numpy()


def rates(m, ids):
    start = ids.shape[1] - 48
    cues = ids[:, start - 1]
    seq = ids[:, start:]
    groups = np.array([[m.id[c] for c in theme] for theme in THEMES])
    match = (seq[:, :, None, None] == groups).any(-1)
    same = (cues[:, None, None] == groups).any(-1)
    # Exclude the cue itself. Each comparison group has four alternatives,
    # so scale its rate to the three remaining same-theme characters.
    within = ((match & same[:, None]).any(-1) & (seq != cues[:, None])).mean(1)
    other = (match & ~same[:, None]).sum((1, 2)) * 3 / (7 * 4 * 48)
    trigrams = [list(zip(s, s[1:], s[2:])) for s in seq]
    return {
        "repeated_trigram": np.array([1 - len(set(t)) / len(t) for t in trigrams]),
        "cue_repeat": (seq == cues[:, None]).mean(1),
        "related": within,
        "background": other,
        "lift": within - other,
        "distinct": np.array([len(set(s)) for s in seq]),
        "markers": (seq == 0).mean(1),
    }


def main():
    m = Daughter.load("../ex76")
    out = {}
    for name in (
        "intact",
        "no_previous",
        "no_copy",
        "neither",
        "heads_cut",
        "pointer_cut",
    ):
        arm = Intervention(m, *ARMS[name])
        ids = generate(arm, 8154)
        r = rates(m, ids)
        if name == "intact":
            base = r
        out[name] = {
            "rates": {k: interval(v) for k, v in r.items()},
            "change": {k: interval(v - base[k]) for k, v in r.items()},
            "example": m.decode(ids[0].tolist()),
        }
        print(name, {k: round(float(v.mean()), 4) for k, v in r.items()}, flush=True)
        Path("continuity.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n"
        )


if __name__ == "__main__":
    main()
