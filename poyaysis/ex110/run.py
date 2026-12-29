"""Run in order. Each step records its own evidence."""

import sys
import numpy as np
from study import (
    E,
    adjacent,
    compare,
    dev,
    directional,
    free,
    grouped,
    held,
    idf,
    persistent,
    pool_score,
    prior,
    record,
    rolling,
    steering,
    unit,
    word_map,
)


def run(letter):
    if letter == "a":
        record(letter, compare(dev, pool_score(E, idf)))
    elif letter == "b":
        record(letter, compare(dev, pool_score(unit(E - prior @ E), idf)))

    elif letter == "c":
        out = {}
        for shuffle in [False, True]:
            f, eig = persistent(shuffle)
            for rank in [8, 32, 64, 128]:
                res = compare(dev, pool_score(f[:, :rank], np.ones(len(E))))
                out[f"{shuffle=}_{rank}"] = {k: v["accuracy"] for k, v in res.items()}
        record(letter, out)
    elif letter == "d":
        score = pool_score(E, idf)
        record(letter, {str(g): adjacent(dev, score, g) for g in (0, 4, 16, 32, 64)})
    elif letter == "e":
        t = directional()
        out = {}
        for name, m in [
            ("forward", t),
            ("reverse", t.T),
            ("symmetric", (t + t.T) / 2),
            ("skew", t - t.T),
        ]:

            def vec(x):
                a = x[x != 0]
                return unit(idf[a] @ E[a])

            def score(a, y):
                return vec(a) @ m @ vec(y)

            out[name] = [adjacent(dev, score), compare(dev, score)["within_novel"]]
        record(letter, out)
    elif letter == "f":
        record(letter, steering(dev))
    elif letter == "g":
        record(letter, grouped(dev, dict(forward=directional() @ (E * idf[:, None]).T)))
    elif letter == "h":
        record(letter, grouped(dev, dict(direct=word_map(), shuffle=word_map(True))))
    elif letter == "i":
        m = word_map()
        options = {"base": (m, 0, 4)}
        for gap in (0, 4, 10):
            for strength in (0.05, 0.1, 0.2):
                options[f"{gap}_{strength}"] = (m, strength, gap)
        record(letter, rolling(dev, options))
    elif letter == "j":
        m = word_map()
        options = {
            "base": (m, 0, 4),
            "rolling": (m, 0.2, 4),
            "shuffled": (word_map(True), 0.2, 4),
        }
        out = rolling(held, options)
        for name, (op, scale, _) in options.items():
            out[name]["free"] = free(held, op, scale, name)
        record(letter, out)


if __name__ == "__main__":
    for step in sys.argv[1:]:
        run(step)
