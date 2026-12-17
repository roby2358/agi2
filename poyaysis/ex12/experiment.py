import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex10"))
from world import boundary, evaluate, learn, propose, world

OUT = Path(__file__).parent


def trial(seed, w):
    _names, d, s, t, absent, kinds = world(seed, True)
    check = boundary(d)
    for mode, threshold in [
        ("transfer", 0.78),
        ("local", 0.70),
        ("matched", 0.78),
        ("strict", 0.9),
        ("veto", 0.70),
    ]:
        rules = learn(world(seed)[1] if mode == "transfer" else d, threshold)
        pred = [set(propose(r, rules, check if mode == "veto" else None)) for r in s]
        for kind in range(4):
            ids = [i for i, k in enumerate(kinds) if k == kind]
            a, b, c = ([x[i] for i in ids] for x in [pred, s, t])
            w.writerow(
                [
                    seed,
                    mode,
                    kind,
                    *evaluate(a, b, c),
                    sum(len(absent[i] & pred[i]) for i in ids),
                    sum(len(absent[i]) for i in ids),
                ]
            )


if __name__ == "__main__":
    with (OUT / "results.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "seed",
                "mode",
                "kind",
                "proposed",
                "correct",
                "precision",
                "recall",
                "violations",
                "forbidden",
            ]
        )
        for seed in range(5):
            trial(seed, w)
