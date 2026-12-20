"""Check quotient maps and learn distinctions from donor disagreements."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex58"))
from sweep import ISSUES, apply, fixtures, induce, outcomes, refine, verbs


def partition(ops, mask):
    visible = verbs(mask)
    domains = [a[visible] for a in ops]
    colors, rules = refine(domains, False)
    maps = [np.eye(len(rules[-1]), dtype=int)[:, c] for c in colors]
    abstract = induce(domains, maps)
    for a, f in zip(domains, maps):
        assert np.array_equal(f @ a, abstract @ f)
    return np.hstack(maps), dict(zip(visible, abstract)), colors, rules


def algebra(donors):
    names = np.concatenate([d[1] for d in donors])
    ids = np.argsort(names)
    names = names[ids].tolist()
    parts = [partition([d[0] for d in donors], m) for m in range(16)]
    fs = [p[0][:, ids] for p in parts]
    classes = [f.argmax(axis=0) for f in fs]
    maps, records = {}, []
    checks = paths = 0
    for a, fa in enumerate(fs):
        for b, fb in enumerate(fs):
            if a == b or a & b != b:
                continue
            r = fb[:, fa.argmax(axis=1)]
            assert np.array_equal(r @ fa, fb)
            assert np.all(r.sum(axis=0) == 1) and np.all(r.sum(axis=1) > 0)
            delta = len(fa) - len(fb)
            assert delta == r.shape[1] - np.linalg.matrix_rank(r)
            maps[a, b] = r
            for i in verbs(b):
                assert np.array_equal(r @ parts[a][1][i], parts[b][1][i] @ r)
                checks += 1
            merges = [
                [names[i], names[j]]
                for i, j in combinations(range(len(names)), 2)
                if classes[a][i] != classes[a][j] and classes[b][i] == classes[b][j]
            ]
            records.append(
                {
                    "start": a,
                    "end": b,
                    "delta": delta,
                    "R": r.tolist(),
                    "merged": merges,
                }
            )
    for (a, b), r in maps.items():
        for (mid, c), s in maps.items():
            if mid == b:
                assert np.array_equal(s @ r, maps[a, c])
                paths += 1
    assert len(maps) == 65 and paths == 110 and checks == 76
    g, k = names.index("governor 1"), names.index("kingdom")
    assert all(classes[m][g] != classes[m][k] for m in (15, 7, 13))
    assert classes[5][g] == classes[5][k]
    issues = np.hstack([a[ISSUES].sum(axis=0) for a, _, _ in donors])[ids]
    assert issues[g] == 1 and issues[k] == 0
    return {
        "names": names,
        "classes": [c.tolist() for c in classes],
        "ranks": list(map(len, fs)),
        "checks": checks,
        "paths": paths,
        "maps": records,
    }


def conflicts(colors, actions):
    # A target not reached anywhere in a complete donor is a negative example.
    c = np.concatenate(colors)
    reached = np.concatenate([a.any(axis=1) for a in actions])
    same = c[:, None] == c[None, :]

    def count(flag):
        return int(same[np.ix_(flag, ~flag)].sum())

    dest = np.concatenate([(group + 1) @ a - 1 for group, a in zip(colors, actions)])
    disagreement = np.triu(same & (dest[:, None] != dest[None, :]), 1)
    return int(disagreement.sum()), count(reached)


def learn(visible_ops, actions, start, target):
    # Evaluate single additions only. Keep the first action on a tie.
    cache = {}

    def evaluate(m):
        if m not in cache:
            _, _, colors, rules = partition(visible_ops, m)
            cache[m] = (conflicts(colors, actions), colors, rules)
        return cache[m]

    def objective(m):
        return evaluate(m)[0][: 1 + int(target)]

    m = start
    path = [m]
    while any(objective(m)):
        options = [m | (1 << i) for i in verbs(7 ^ m)]
        best = min(options, key=objective, default=m)
        if objective(best) >= objective(m):
            break
        m = best
        path.append(m)
    _counts, colors, rules = evaluate(m)
    trace = {
        "path": path,
        "probes": {str(k): v[0] for k, v in sorted(cache.items())},
        "resolved": not any(objective(m)),
    }
    return trace, rules, outcomes(actions, colors)


def predict(visible, mask, rules, choices):
    colors = apply(visible[verbs(mask)], rules, False)
    assert colors is not None
    answers = []
    for c in colors:
        options = choices[str(c)]
        if len(options) != 1:
            answers.append(None)
        else:
            answers.append(np.flatnonzero(colors == options[0]).tolist())
    return answers


def grade(pred, hospital):
    ops, names, truth = hospital
    result = {}
    for i, p in enumerate(pred):
        if p is None:
            result[names[i]] = "conflict"
        elif not p:
            assert not ops[ISSUES, :, i].any()
            result[names[i]] = "absent"
        else:
            result[names[i]] = {
                "count": len(p),
                "candidates": sorted(names[p]),
                "documents": sorted(names[j] for j in p if truth[j] == 4),
                "hit": bool(ops[ISSUES, p, i].any()),
            }
    return dict(sorted(result.items()))


def run(seed, flat):
    *donors, hospital = fixtures(seed, flat)
    visible = [a[:ISSUES].copy() for a, _, _ in donors]
    actions = [a[ISSUES] for a, _, _ in donors]
    plans = []
    for target in (False, True):
        for start in range(8):
            trace, rules, choices = learn(visible, actions, start, target)
            end = trace["path"][-1]
            pred = predict(hospital[0][:ISSUES].copy(), end, rules, choices)
            plans.append((trace, pred))
    # Only now reveal scoring data and run the exhaustive donor comparison.
    baseline = json.loads((HERE.parent / "ex58/results.json").read_text())[
        ("flat" if flat else "chain") + "-outgoing"
    ]["tests"]
    algebra_result = algebra(donors)
    assert algebra_result["ranks"] == [t["rank"] for t in baseline]
    for m, c in enumerate(algebra_result["classes"]):
        assert dict(zip(algebra_result["names"], c)) == baseline[m]["classes"]
    exhaustive = [conflicts(partition(visible, m)[2], actions) for m in range(8)]
    for i, (trace, pred) in enumerate(plans):
        start, end = trace["path"][0], trace["path"][-1]
        trace["scores"] = grade(pred, hospital)
        assert trace["scores"] == baseline[end]["transfer"]["scores"]
        sufficient = [
            m
            for m, v in enumerate(exhaustive)
            if m & start == start and not any(v[: 1 + i // 8])
        ]
        trace["minimal"] = [
            m for m in sufficient if not any(k != m and k & m == k for k in sufficient)
        ]
        assert trace["resolved"] == bool(sufficient)
        if sufficient:
            assert end in trace["minimal"]
        scores = list(trace["scores"].values())
        assert scores.count("absent") == 12
        assert sum(isinstance(v, dict) and v["hit"] for v in scores) == 5
    if not flat:
        original = json.loads((HERE.parent / "ex57/results.json").read_text())
        assert (
            plans[8][0]["scores"]["chief physician 1"]["count"]
            == original["transfer"]["candidates_per_positive"]
        )
        assert (
            plans[1][0]["scores"]["chief physician 1"]["count"]
            == original["without_belongs"]["candidates"]
        )
    return {
        "algebra": algebra_result,
        "exhaustive": exhaustive,
        "action": [p[0] for p in plans[:8]],
        "targets": [p[0] for p in plans[8:]],
    }


if __name__ == "__main__":
    results = {}
    for graph in ("chain", "flat"):
        report = run(57, graph == "flat")
        for seed in range(58, 68):
            assert run(seed, graph == "flat") == report
        results[graph] = report
        print(graph, report["exhaustive"])
        for goal in ("action", "targets"):
            print(goal, [(r["path"], r["minimal"]) for r in report[goal]])
    (HERE / "results.json").write_text(json.dumps(results) + "\n")
