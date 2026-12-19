"""Exhaustive relation removal on ex57's worlds."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex57"))
from experiment import ACTIONS, BELONGS, DOMAINS, ISSUES, ROLES, world
from quotient import induce, residual, signature


def verbs(mask):
    return [i for i in range(4) if mask & (1 << i)]


def rows(ops, colors, incoming):
    base = signature(ops, colors)
    if not incoming:
        return base
    return [key + tuple(tuple(sorted(set(colors[row.nonzero()[0]].tolist())))
                        for row in ops[:, i, :])
            for i, key in enumerate(base)]


def refine(domains, incoming):
    colors = [np.zeros(a.shape[-1], dtype=int) for a in domains]
    rules = []
    width = 1
    while True:
        keys = [rows(a, c, incoming) for a, c in zip(domains, colors)]
        rule = {k: i for i, k in enumerate(sorted(set().union(*keys)))}
        rules.append(rule)  # Validate even the final stable signatures on transfer.
        if len(rule) == width:
            return colors, rules
        colors = [np.array([rule[k] for k in group]) for group in keys]
        width = len(rule)


def apply(ops, rules, incoming):
    colors = np.zeros(ops.shape[-1], dtype=int)
    for rule in rules:
        keys = rows(ops, colors, incoming)
        if any(k not in rule for k in keys):
            return None
        colors = np.array([rule[k] for k in keys])
    return colors


def outcomes(actions, colors):
    """Collect every donor outcome, including absence, for each source class."""
    choices = {}
    for action, c in zip(actions, colors):
        for source, target in zip(c, (c + 1) @ action - 1):
            choices.setdefault(int(source), set()).add(int(target))
    return {str(k): sorted(v) for k, v in sorted(choices.items())}


def transfer(donors, colors, hospital, visible, rules, incoming):
    choices = outcomes([d[0][ISSUES] for d in donors], colors)
    ops, names, truth = hospital
    projected = apply(ops[visible], rules, incoming)
    scores = {}
    for i, name in enumerate(names):
        if projected is None:
            scores[name] = "unmapped"
            continue
        options = choices.get(str(projected[i]), [])
        if len(options) != 1:
            scores[name] = "conflict" if options else "undefined"
        elif options == [-1]:
            scores[name] = "absent" if not ops[ISSUES, :, i].any() else "false absence"
        else:
            ids = np.flatnonzero(projected == options[0])
            scores[name] = dict(count=len(ids), candidates=sorted(names[ids]),
                                documents=sorted(names[ids[truth[ids] == 4]]),
                                hit=bool(ops[ISSUES, ids, i].any()))
    return dict(outcomes=choices, scores=dict(sorted(scores.items())))


def minima(masks):
    minimal = sorted(m for m in masks if not any(n != m and n & m == n for n in masks))
    size = min(map(int.bit_count, minimal), default=None)
    return dict(minimal=minimal, shortest=[m for m in minimal if m.bit_count() == size])


def evidence(kept):
    return dict(separates=kept, keep=minima(kept),
                remove=minima([15 ^ m for m in range(16) if m not in kept]))


def sweep(worlds, incoming):
    donors, hospital = worlds[:-1], worlds[-1]
    partitions, tests = [], []
    for mask in range(16):
        visible = verbs(mask)
        domains = [d[0][visible] for d in donors]
        colors, rules = refine(domains, incoming)
        rank = len(rules[-1])
        maps = [np.eye(rank, dtype=int)[:, c] for c in colors]
        abstract = induce(domains, maps)
        assert all(residual(a, f, abstract) == 0 for a, f in zip(domains, maps))
        partition = {name: int(k) for (_, names, _), c in zip(donors, colors)
                     for name, k in zip(names, c)}
        partitions.append(partition)
        record = dict(retained=[ACTIONS[i] for i in visible], rank=rank,
                      kernel=len(partition)-rank, classes=dict(sorted(partition.items())))
        if mask < 8:
            record["transfer"] = transfer(donors, colors, hospital, visible, rules, incoming)
        tests.append(record)

    labels = {name: ROLES[r] for _, names, roles in donors for name, r in zip(names, roles)}
    pairs = {}
    for x, y in combinations(sorted(labels), 2):
        kept = [m for m, p in enumerate(partitions) if p[x] != p[y]]
        assert all(m | (1 << i) in kept for m in kept for i in range(4))
        if kept:
            key = " / ".join(sorted([labels[x], labels[y]]))
            group = pairs.setdefault(key, dict(entities=[], **evidence(kept)))
            assert group["separates"] == kept
            group["entities"].append([x, y])
    roles = {}
    for role in ROLES:
        others = [g["separates"] for key, g in pairs.items() if role in key.split(" / ")]
        roles[role] = evidence([m for m in range(16) if len(others) == len(ROLES)-1 and all(m in s for s in others)])
    for m, test in enumerate(tests):
        test["new_merges"] = [k for k, g in pairs.items() if m not in g["separates"]]
    return dict(tests=tests, pairs=pairs, roles=roles)


def fixtures(seed, flat):
    worlds = [world(domain, i, seed+i) for i, domain in enumerate(DOMAINS, 2)]
    if flat:
        for ops, _, _ in worlds:
            belongs = ops[BELONGS]
            # Redirect every two-step membership path to its endpoint.
            paths = belongs @ belongs
            cols = paths.any(axis=0)
            belongs[:, cols] = paths[:, cols]
    return worlds


def run():
    results = {}
    for graph in ("chain", "flat"):
        for mode in ("outgoing", "both"):
            key = graph + "-" + mode
            result = sweep(fixtures(57, graph == "flat"), mode == "both")
            for seed in range(58, 68):
                assert sweep(fixtures(seed, graph == "flat"), mode == "both") == result
            results[key] = result
            print(key, [t["rank"] for t in result["tests"]])
            print({r: e["keep"]["minimal"] for r, e in result["roles"].items()})
            for t in result["tests"][:8]:
                scores = t["transfer"]["scores"]
                assert all((v == "conflict" or (isinstance(v, dict) and v["hit"] and len(v["documents"]) == 5))
                           if name.startswith("chief physician") else v in ("absent", "conflict")
                           for name, v in scores.items())
                answer = scores["chief physician 1"]
                print(t["retained"], answer["count"] if isinstance(answer, dict) else answer,
                      list(scores.values()).count("absent"))
    assert not results["flat-outgoing"]["roles"]["unit"]["separates"]
    assert not results["flat-outgoing"]["roles"]["document"]["separates"]
    baseline = json.loads((HERE.parent / "ex57/results.json").read_text())
    tests = results["chain-outgoing"]["tests"]
    for m, count in [(7, baseline["transfer"]["candidates_per_positive"]),
                     (3, baseline["without_belongs"]["candidates"])]:
        scores = tests[m]["transfer"]["scores"]
        assert list(scores.values()).count("absent") == 12
        answers = [v for v in scores.values() if isinstance(v, dict)]
        assert len(answers) == 5 and all(a["count"] == count and a["hit"] for a in answers)
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
