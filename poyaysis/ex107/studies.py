"""Execute a study against the common ex107 bank."""

import json
import sys
import importlib
import numpy as np
from bank import ROOT, CACHE

LABELS = ["real", "random", "matched", "shuffle", "later", "copy", "samefirst"]
STUDIES = ["ex107" + c for c in "bcdefghijk"]


def load_bank():
    with np.load(CACHE) as f:
        return dict(f)


def compare(v, valid):
    if v.shape != (len(valid), len(LABELS)) or not np.isfinite(v).all():
        raise ValueError("Each score must be finite and shaped like the candidate bank")
    metrics = {}
    for j, key in enumerate(LABELS[1:], 1):
        d = v[:, 0] - v[:, j]
        if key == "samefirst":
            d = d[valid]
        tie = np.abs(d) <= 1e-10
        points = (d > 1e-10) + 0.5 * tie
        metrics[key] = dict(
            n=len(d),
            rate=float(points.mean()),
            ties=int(tie.sum()),
            se=float(points.std() / np.sqrt(len(d))),
        )
    return metrics


def run(name):
    if name not in STUDIES:
        raise ValueError(name)
    bank = load_bank()
    scores = importlib.import_module(name + ".study").score(bank)
    valid = bank["valid"]
    metrics = {
        key: compare(np.asarray(v, dtype=float), valid) for key, v in scores.items()
    }
    print(*LABELS[1:])
    for key, row in metrics.items():
        print(key, *[round(m["rate"] * 100, 2) for m in row.values()])

    def show(row):
        return " ".join(bank["terms"][row])

    examples = [
        dict(
            index=int(i),
            call=show(bank["x"][i]),
            answers=[show(row) for row in bank["y"][i]],
            scores={key: np.asarray(v[i]).tolist() for key, v in scores.items()},
        )
        for i in np.flatnonzero(valid)[:5]
    ]
    data = dict(
        labels=LABELS,
        train=len(bank["train"]),
        primary=next(iter(scores)),
        metrics=metrics,
        examples=examples,
    )
    (ROOT / name / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def chat(name):
    """Live comparisons using the exact call and answer lengths of the bank."""
    bank = load_bank()
    ids = {t: i for i, t in enumerate(bank["terms"])}
    score = importlib.import_module(name + ".study").score
    print("+", name, "· 24 words | 12 words | 12 words · /help")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if line == "/exit":
            break
        fields = [[ids.get(w, 0) for w in s.split()] for s in line.split("|")]
        if list(map(len, fields)) != [24, 12, 12]:
            print(
                "+ Supply call | answer | alternative in lowercase words. Higher wins. /exit"
            )
            continue
        if any(0 in p for p in fields):
            print("+ Unknowns map to <unk>.")
        local = dict(bank, x=np.array(fields[:1]), y=np.array([fields[1:]]))
        for key, v in score(local).items():
            print(f"+ {key:24} {v[0, 0]:10.5f} {v[0, 1]:10.5f}")


if __name__ == "__main__":
    run(sys.argv[1])
