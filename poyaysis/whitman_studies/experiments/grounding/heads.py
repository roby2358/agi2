"""Replay the same eleven conditions against both existing checkpoints."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split
from experiments.analogy.study import Study, probe_details
from model import cases

from .parts import BUILD

STEPS = range(11)


def score(bank, held, shared, tail):
    study = Study(bank)
    results, details = probe_details(study, STEPS)
    totals = np.zeros((11, 4))
    n = rare = 0
    for x, y in cases(encode(held, bank["terms"])):
        word = bank["terms"][y]
        if word not in shared or y in x:
            continue
        n += 1
        rare += int(word in tail)
        seen = np.unique(x)
        for i, p in study.distributions(x, STEPS):
            hit = (p > p[y]).sum() < 32
            loss = -np.log2(p[y] / (1 - p[seen].sum()))
            totals[i] += [loss, hit, loss * (word in tail), hit * (word in tail)]
    for i, metrics in enumerate(totals / [n, n, rare, rare]):
        results[i].update(zip(("bits", "access", "tail_bits", "tail_access"), metrics))
        print(
            i,
            metrics.round(5),
            results[i]["wins"],
            results[i]["complete"],
            results[i]["top32"],
        )
    print(n, rare, [d["signal_wins"] for d in details], results[9]["families"])
    return {"n": n, "tail": rare, "results": results, "diagnostics": details}


def run(path):
    _, held = split(path)
    source = path.read_bytes()
    banks = {}
    for name, file, data in [
        ("original", MODEL, source),
        (
            "grounded",
            BUILD / "weights.npz",
            source + (BUILD / "grounding.txt").read_bytes(),
        ),
    ]:
        with np.load(file) as weights:
            banks[name] = dict(weights)
        assert banks[name]["digest"] == hashlib.sha256(data).hexdigest()
    shared = set.intersection(*(set(b["terms"][1:]) for b in banks.values()))
    tail = shared - set(banks["original"]["terms"][:101])
    report = {name: score(bank, held, shared, tail) for name, bank in banks.items()}
    assert report["original"]["n"] == report["grounded"]["n"]
    Path(__file__).with_name("heads.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
