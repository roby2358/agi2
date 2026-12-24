"""Freeze the I-love-you reversal and vary the verb or the participants."""

import json
from pathlib import Path

import numpy as np

from intertwine import FIT, action, context, discrete, edited, gain, samples, update


def responses(m, rows, text):
    x = context(m, edited(m, rows, text, 1))
    return np.stack([update(m, x, 1, h)[:, -1].numpy() for h in range(2)])


def main():
    m, rows = samples()
    src = responses(m, rows[:FIT], "我愛你")
    delta = responses(m, rows[:FIT], "你愛我") - src
    result = {}
    cases = [
        (a, a[::-1])
        for a in [
            "我愛你",
            "我想你",
            "我問你",
            "我等你",
            "我和你",
            "我愛她",
            "他愛她",
            "風和雨",
        ]
    ]
    cases.extend([("我愛你", "我愛我"), ("我愛你", "你愛你"), ("她愛你", "她愛我")])
    for phrase, target_text in cases:
        key = phrase + "→" + target_text
        y = responses(m, rows[FIT:], phrase)
        target = responses(m, rows[FIT:], target_text) - y
        result[key] = []
        for h in range(2):
            z = np.concatenate([src[h], y[h]])
            result[key].append(
                {
                    "mean": gain(target[h], delta[h].mean(0)),
                    "affine": gain(target[h], action(z, delta[h])),
                    "tree": gain(target[h], discrete(z, delta[h])),
                }
            )
        print(key, result[key], flush=True)
    Path("swap.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
