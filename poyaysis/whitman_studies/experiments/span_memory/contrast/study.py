"""Compare what the writer notices with what its reader can recover."""

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split, words
from experiments.grounding.parts import BUILD
from model import Model

from ..study import verse
from .heads import Dual, Frames

ROOT = Path(__file__).parent


def score(mem, examples, literal):
    columns = len(mem.modes)
    totals = []
    for a, b, c, d, q, r, u, v in examples:
        wins = np.zeros(columns if literal else columns * 2 + 1)
        for swap in (False, True):
            pairs = [(a, d), (c, b)] if swap else [(a, b), (c, d)]
            for first, second in (pairs, pairs[::-1]):
                stream = [*first[0], first[1], *second[0], second[1]]
                mem.reset()
                for token in stream:
                    mem.write(token)
                for side, cue in enumerate([q, r]):
                    good, bad = (v, u) if side ^ swap else (u, v)
                    if literal:
                        signal = mem.read(cue)
                    else:
                        read, out = mem.outputs(stream + [cue])
                        signal = np.vstack((read, out))
                    wins += signal[:, good] > signal[:, bad]
        totals.append(wins)
    names = list(mem.modes)
    if not literal:
        names.extend("output_" + m for m in ("baseline", *mem.modes))
    print(len(examples), "families")
    results = {}
    for name, row in zip(names, np.array(totals).T, strict=True):
        results[name] = {
            "wins": int(row.sum()),
            "total": 8 * len(row),
            "complete": int((row == 8).sum()),
        }
        print(name, results[name])
    return results


def controlled(mem, extra, shared):
    feelings = [
        row
        for row in extra
        if len(row) == 6
        and row[:2] == ["i", "felt"]
        and row[-2] == "the"
        and set(row) <= shared
    ]
    rows = encode(feelings, mem.model.terms)
    weights = []
    for row in rows:
        mem.reset()
        for token in row[:-1]:
            mem.write(token)
        weights.append(mem.attention(row[-1])[:, ::-1])
    mean = np.mean(weights, axis=0)
    print(mean.round(3))
    pairs = [
        (a[:-1], a[-1], b[:-1], b[-1], a[2], b[2], a[-1], b[-1])
        for a, b in combinations(rows, 2)
        if a[3] == b[3] and len({a[2], b[2], a[-1], b[-1]}) == 4
    ]
    # Each pair of emotions and nouns appears once, even if both assignments occur.
    groups = {}
    for ex in pairs:
        key = (ex[0][3], tuple(sorted(ex[4:6])), tuple(sorted(ex[6:])))
        groups[key] = ex
    chosen = list(groups.values())
    np.random.default_rng(97).shuffle(chosen)
    return {
        "n": len(rows),
        "mean": dict(zip(mem.modes, mean.tolist())),
        "eligible": len(groups),
        "literal": score(mem, chosen[:128], True),
    }


def transfer(mem):
    idx = mem.model.index
    lines = (ROOT.parents[1] / "analogy" / "probes.txt").read_text().splitlines()
    examples = []
    for line in lines:
        a, b, c, d, q, r, u, v = [idx[w] for w in line.split()]
        first, second = (
            [idx["i"], idx["felt"], key, idx["in"], idx["the"]] for key in (a, c)
        )
        examples.append((first, b, second, d, q, r, u, v))
    return score(mem, examples, False)


def run(path):
    rows, held = split(path)
    data = (BUILD / "grounding.txt").read_bytes()
    extra = [words(line) for line in data.decode().splitlines()]
    with np.load(BUILD / "weights.npz") as weights:
        bank = dict(weights)
    assert bank["digest"] == hashlib.sha256(path.read_bytes() + data).hexdigest()
    with np.load(MODEL) as original:
        shared = set(original["terms"][1:]) & set(bank["terms"][1:])
    frames = Frames(encode(rows[len(held) :] + extra, bank["terms"]))
    mem = Dual(Model(bank), bank, frames)
    report = controlled(mem, extra, shared)
    report["transfer"] = transfer(mem)
    mem.supported = mem.eligible = 0
    report["verse"] = verse(mem, held, shared)
    report["coverage"] = [mem.supported, mem.eligible]
    print(report["coverage"])
    # Post-run controls. Keep the original embeddings and the same test pairs.
    rng = np.random.default_rng(97)
    rng.shuffle(frames.data[:, -1])
    report["shuffled_endings"] = controlled(mem, extra, shared)
    shuffles = []
    for _ in range(12):
        result = controlled(mem, extra, shared)
        shuffles.append(result["literal"]["distinction"])
        rng.shuffle(frames.data[:, -1])
    report["shuffle_trials"] = shuffles
    del mem, frames
    other = [r for r in extra if r[:2] != ["i", "felt"]]
    restricted = Frames(encode(rows[len(held) :] + other, bank["terms"]))
    report["excluded_frame"] = controlled(
        Dual(Model(bank), bank, restricted), extra, shared
    )
    (ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
