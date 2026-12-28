"""Controlled exchange and next-word evaluation for dynamic relationship writes."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from compiler import MODEL, encode, split, words
from experiments.grounding.parts import BUILD, SCENES
from experiments.relations.study import scene_tasks, unit
from model import WINDOW, Model

from .memory import MODES, Memory

ROOT = Path(__file__).parent
OUTPUTS = ("baseline", *MODES)
FILLER = ["and", "in", "the", "still", "of", "the", "long", "and", "quiet", "night"]


def exchanges(mem, gap, literal):
    index = mem.model.index
    filler = [index[w] for w in FILLER[:gap]]
    rows = (ROOT.parent / "analogy" / "probes.txt").read_text().splitlines()
    width = len(MODES) if literal else len(MODES) + len(OUTPUTS)
    scores = np.zeros((len(rows), width))
    for i, line in enumerate(rows):
        a, b, c, d, q, r, u, v = [index[w] for w in line.split()]
        assert not set(filler) & {a, b, c, d, q, r, u, v}
        if literal:
            q, r, u, v = a, c, b, d
        for swap in [0, 1]:
            pairs = (
                [[a, *filler, d], [c, *filler, b]]
                if swap
                else [[a, *filler, b], [c, *filler, d]]
            )
            for first, second in (pairs, pairs[::-1]):
                stream = first + second
                mem.reset()
                for token in stream:
                    mem.write(token)
                for side, cue in enumerate([q, r]):
                    good, bad = (v, u) if side ^ swap else (u, v)
                    if literal:
                        s = mem.read(cue)
                    else:
                        signal, output = mem.outputs(stream + [cue])
                        s = np.vstack((signal, output))
                    scores[i] += s[:, good] > s[:, bad]
    names = list(MODES)
    if not literal:
        names.extend("out_" + name for name in OUTPUTS)
    return {
        name: {
            "wins": int(row.sum()),
            "complete": int((row == 8).sum()),
            "families": row.astype(int).tolist(),
        }
        for name, row in zip(names, scores.T, strict=True)
    }


def verse(mem, held, shared):
    outputs = ("baseline", *mem.modes)
    totals = np.zeros((len(outputs), 3))
    n = 0
    for row in encode(held, mem.model.terms):
        mem.reset()
        for i, cue in enumerate(row[:-1]):
            prefix = row[max(0, i + 1 - WINDOW) : i + 1]
            y = row[i + 1]
            if y not in prefix and mem.model.terms[y] in shared:
                _, out = mem.outputs(prefix)
                seen = np.unique(prefix)
                mass = 1 - out[0, seen].sum()
                assert np.allclose(out.sum(1), 1)
                assert np.all(out[:, seen] == out[0, seen])
                totals[:, 0] -= np.log2(out[:, y] / mass)
                totals[:, 1] += (out > out[:, y, None]).sum(1) < 32
                totals[:, 2] += out.argmax(1) == y
                n += 1
            mem.write(cue)
    print(n, totals / n, flush=True)
    return {
        "n": n,
        "metrics": {
            name: dict(zip(["bits", "top32", "top1"], row))
            for name, row in zip(outputs, totals / n, strict=True)
        },
    }


def scenes(mem, gap):
    # Build stimuli only in the evaluator. The writer sees one token per call.
    index = mem.model.index
    ids = {}
    for nouns, adjs, verbs, *_ in SCENES:
        for noun in nouns.split():
            for x, y in [(a, noun) for a in adjs.split()] + [
                (noun, v) for v in verbs.split()
            ]:
                if x in index and y in index:
                    ids.setdefault((index[x], index[y]), len(ids))
    pairs = np.array(list(ids))
    filler = [index[w] for w in FILLER[:gap]]
    states = []
    for a, b in pairs:
        mem.reset()
        for token in [a, *filler, b]:
            mem.write(token)
        states.append(mem.state.reshape(len(MODES), -1).astype("f"))
    report = {}
    tasks = scene_tasks(mem.model.terms, ids)
    for mode, frames in zip(MODES, np.array(states).transpose(1, 0, 2), strict=True):
        normalized = unit(frames.astype(float))
        sim = normalized @ normalized.T
        report[mode] = {}
        for name, examples in tasks.items():
            keep = [row for row in examples if len(set(pairs[list(row)].ravel())) == 8]
            if not keep:
                continue
            a, b, c, d = np.unique(keep, axis=0).T
            diff = sim[a, b] + sim[c, d] - sim[a, d] - sim[c, b]
            report[mode][name] = {
                "n": len(a),
                "accuracy": float(np.mean((diff > 1e-9) + 0.5 * (abs(diff) <= 1e-9))),
            }
    print(gap, report, flush=True)
    return report


def feeling_writes(mem, shared):
    # Post-run diagnostic on the existing six-word feeling frame.
    index = mem.model.index
    weights = []
    example = []
    for line in (BUILD / "grounding.txt").read_text().splitlines():
        tokens = words(line)
        if len(tokens) != 6 or tokens[:2] != ["i", "felt"] or tokens[-2] != "the":
            continue
        if not all(t in shared for t in tokens):
            continue
        mem.reset()
        for t in tokens[:-1]:
            mem.write(index[t])
        weights.append(mem.attention(index[tokens[-1]])[2, ::-1])
        if tokens == ["i", "felt", "happy", "in", "the", "field"]:
            example = weights[-1].tolist()
    return {
        "n": len(weights),
        "mean": np.mean(weights, axis=0).tolist(),
        "happy_field": example,
    }


def run(path):
    _, held = split(path)
    banks = {}
    for label, file in [("verse", MODEL), ("combined", BUILD / "weights.npz")]:
        with np.load(file) as weights:
            banks[label] = dict(weights)
        data = path.read_bytes()
        if label == "combined":
            data += (BUILD / "grounding.txt").read_bytes()
        assert banks[label]["digest"] == hashlib.sha256(data).hexdigest()
    shared = set.intersection(*(set(b["terms"][1:]) for b in banks.values()))
    results = {}
    for label, bank in banks.items():
        mem = Memory(Model(bank), bank)
        report = {}
        for gap in (0, 1, 3, 5):
            for literal in (True, False):
                name = ("literal" if literal else "analogy") + str(gap)
                report[name] = exchanges(mem, gap, literal)
                print(
                    label,
                    name,
                    [(s["wins"], s["complete"]) for s in report[name].values()],
                    flush=True,
                )
        report["verse"] = verse(mem, held, shared)
        if label == "combined":
            for gap in (0, 3):
                report["scene" + str(gap)] = scenes(mem, gap)
        report["feelings"] = feeling_writes(mem, shared)
        print(report["feelings"])
        results[label] = report
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
