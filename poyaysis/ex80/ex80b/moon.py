"""Exploratory follow-up on partial associations with nighttime versus daylight."""

import json
import numpy as np
from engine import Engine, NAMES, ROOT
from fidelity import mass
from estimates import summary
from semantic import Daughter

NIGHT = "月星宵"
DAY = "日朝午"
TARGETS = {"night": "夜晚", "day": "早明", "other": "衣手歌酒樹舟"}
CASES = {
    "moon": "月",
    "night": NIGHT,
    "day": DAY,
    "switch": "月星午",
    "repeat": "月月月",
}


def moon_ids(m):
    omit = NIGHT + DAY + "".join(TARGETS.values())
    assert all(c in m.id for c in omit)
    pool = [i for i, c in enumerate(m.vocab) if c.isalpha() and c not in omit]
    rng = np.random.default_rng(80822)
    base = np.stack([rng.choice(pool, 22, replace=False) for _ in range(96)])
    base[:, [0, 8, 16]] = m.encode("~，。")
    return base


def measure(m, sim):
    ids = moon_ids(m)

    def scores(x):
        lp = sim.forward(x)[0]
        return {k: mass(lp, m.encode(text)) for k, text in TARGETS.items()}

    ref = scores(ids)
    out = {}
    for label, text in CASES.items():
        x = ids.copy()
        x[:, 12 - len(text) : 12] = m.encode(text)
        values = {k: v - ref[k] for k, v in scores(x).items()}
        values["contrast"] = values["night"] - values["day"]
        values["day_relative"] = values["day"] - values["other"]
        out[label] = {k: summary(v) for k, v in values.items()}
    return out


if __name__ == "__main__":
    m = Daughter.load("../ex76")
    results = {}
    for name in NAMES:
        results[name] = measure(m, Engine(name))
        print(
            name,
            {k: v["contrast"]["mean"] for k, v in results[name].items()},
            flush=True,
        )
    (ROOT / "moon.json").write_text(json.dumps(results, indent=1) + "\n")
