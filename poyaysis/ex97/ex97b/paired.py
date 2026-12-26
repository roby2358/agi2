"""Matched continuations. The generator never receives the associate sets."""

import json
from dual import Dual, HERE, words
from streams import split
from evaluate import Style

PAIRS = [
    (
        "sea ocean waves shore sailor boat tide waters",
        "death grave dead dying burial coffin dust funeral",
    ),
    (
        "ship sailor ocean shore sail ships boat waves",
        "city streets houses crowd people building town street",
    ),
    (
        "night moon stars darkness shadow sleep dark dreams",
        "day sun dawn morning light noon bright summer",
    ),
    (
        "war soldiers battle army soldier camp flag guns",
        "love mother child heart kiss lovers woman children",
    ),
    (
        "tree leaves woods forest grass green flowers branches",
        "song music voice singing songs sing sound heard",
    ),
]
PROMPTS = ["i see the", "i hear", "o my soul", "where the"]
ARMS = {
    "D": ([], 0, "sum"),
    "first": ([0], 2, "sum"),
    "second": ([1], 2, "sum"),
    "static": ([0, 1], 0, "sum"),
    "once": ([0, 1], 1, "sum"),
    "twice": ([0, 1], 2, "sum"),
    "four": ([0, 1], 4, "sum"),
    "product": ([0, 1], 2, "product"),
}


GATED = {"abstain_" + name: arm for name, arm in ARMS.items() if arm[1]}
ARMS.update(GATED)


def main():
    engine = Dual()
    style = Style(split()[0])
    result = {}
    for name, (indices, passes, mode) in ARMS.items():
        engine.abstain = name in GATED
        rows = []
        for i, pair in enumerate(PAIRS):
            cues = [s.split()[0] for s in pair]
            targets = [set(s.split()[1:]) for s in pair]
            for j, text in enumerate(PROMPTS):
                seed = 9700 + 4 * i + j
                _, sample = engine.generate(
                    text, [cues[k] for k in indices], mode, passes, seed, 96
                )
                ws = words(sample)
                a, b = [sorted(set(ws) & t) for t in targets]
                rows.append(
                    dict(
                        pair=cues,
                        prompt=text,
                        seed=seed,
                        a=a,
                        b=b,
                        echo=sum(w in cues for w in ws),
                        adjacent=sum(x == y for x, y in zip(ws, ws[1:])),
                        sample=sample,
                    )
                )
        stats = style.report([r["sample"] for r in rows])
        stats.update(
            first=sum(bool(r["a"]) for r in rows),
            second=sum(bool(r["b"]) for r in rows),
            both=sum(bool(r["a"] and r["b"]) for r in rows),
            hits=sum(len(r["a"]) + len(r["b"]) for r in rows),
            echo=sum(r["echo"] for r in rows),
            adjacent=sum(r["adjacent"] for r in rows),
        )
        print(name, stats, flush=True)
        result[name] = dict(stats=stats, rows=rows)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
