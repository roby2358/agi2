"""Construct the quotient on three worlds. Score a fourth with all issues hidden."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np

from quotient import discover, induce, project, residual

HERE = Path(__file__).resolve().parent
# Synthetic extensions of the ex15 fixtures. Only the display and scorer see names.
DOMAINS = {
    "kingdom": ("king", "governor", "province", "decree"),
    "corporation": ("CEO", "manager", "division", "directive"),
    "school": ("principal", "department head", "department", "policy"),
    "hospital": ("director", "chief physician", "ward", "medical protocols"),
}
ROLES = ("organization", "leader", "manager", "unit", "document")
ACTIONS = ("leads", "manages", "belongs", "issues")
LEADS, MANAGES, BELONGS, ISSUES = range(4)


def world(domain, branches, seed):
    leader, *local = DOMAINS[domain]
    names = [domain, leader]
    truth = [0, 1]
    for i in range(branches):
        names.extend(f"{name} {i+1}" for name in local)
        truth.extend([2, 3, 4])
    ids = np.random.default_rng(seed).permutation(len(names))
    ops = np.zeros((4, len(names), len(names)), dtype=int)
    ops[LEADS, ids[0], ids[1]] = 1
    for i in range(branches):
        manager, unit, doc = ids[2 + 3 * i : 5 + 3 * i]
        ops[MANAGES, unit, manager] = 1
        ops[BELONGS, ids[0], unit] = 1
        ops[BELONGS, unit, doc] = 1
        ops[ISSUES, doc, manager] = 1
    order = np.argsort(ids)
    return ops, np.array(names)[order], np.array(truth)[order]


def fit():
    donors = [world(domain, i, 57 + i) for i, domain in enumerate(list(DOMAINS)[:3], 2)]
    systems = [ops for ops, _, _ in donors]
    rules = discover([ops[:ISSUES] for ops in systems])
    maps = [project(ops[:ISSUES], rules) for ops in systems]
    abstract = induce(systems, maps)
    # Label the anonymous classes for reporting using the first donor only.
    labels = np.array([donors[0][2][row.argmax()] for row in maps[0]])
    return donors, rules, maps, abstract, labels


def predict(f, abstract):
    """Columns specify predicted target classes, including absent transitions."""
    return abstract[ISSUES] @ f


def correct(prediction, truth):
    return int(np.all(prediction == truth, axis=0).sum())


def run():
    donors, rules, maps, abstract, labels = fit()
    results = {"refinement": [len(rule) for rule in rules], "domains": {}}
    test, names, truth = world("hospital", 5, 62)
    f = project(test[:ISSUES], rules)
    prediction = predict(f, abstract)
    for name, (ops, _, roles), mapping in zip(
        DOMAINS, donors + [(test, names, truth)], maps + [f]
    ):
        recovered = labels[mapping.argmax(axis=0)]
        results["domains"][name] = dict(
            size=len(roles),
            rank=int(np.linalg.matrix_rank(mapping)),
            right=int((roles == recovered).sum()),
            residual=residual(ops, mapping, abstract),
        )
        assert np.array_equal(recovered, roles)
        assert residual(ops, mapping, abstract) == 0
    # Score against an independently labeled target, even for a bad map.
    oracle = np.eye(len(labels), dtype=int)[:, np.argsort(labels)[truth]]
    managers = np.flatnonzero(truth == 2)
    units = np.flatnonzero(truth == 3)
    documents = np.flatnonzero(truth == 4)
    assert np.array_equal(prediction, oracle @ test[ISSUES])
    assert np.array_equal(f[:, documents[0]], f[:, documents[1]])
    results["transfer"] = dict(
        positive=len(managers),
        absent=len(truth) - len(managers),
        candidates_per_positive=len(documents),
    )
    # All 5! bijections have the same quotient. Score one fixed concrete guess.
    alternatives = 0
    hits = 0
    for order in permutations(documents):
        issues = np.zeros_like(test[ISSUES])
        issues[order, managers] = 1
        assert np.array_equal(f @ issues, prediction)
        alternatives += 1
        hits += int((documents == order).sum())
    results["concrete"] = dict(
        compatible=alternatives, hits=hits, trials=alternatives * len(managers)
    )
    # Change the true target class of k hidden edges. Keep every input fixed.
    damage = []
    for k in range(len(managers) + 1):
        changed = test.copy()
        changed[ISSUES, :, managers[:k]] = 0
        changed[ISSUES, units[:k], managers[:k]] = 1
        target = oracle @ changed[ISSUES]
        damage.append(
            dict(
                changed=k,
                right=correct(prediction[:, managers], target[:, managers]),
                residual_squared=round(residual(changed, f, abstract) ** 2),
            )
        )
    results["damage"] = damage
    # Hospital-only inspection. All donors induce zero for this operator.
    private = np.zeros_like(test[0])
    private[units[0], np.flatnonzero(truth == 1)[0]] = 1
    results["inspection_residual"] = residual(private, f, np.zeros_like(abstract[0]))
    # A wrong correspondence, a vacuous solution and a total coverage collapse.
    controls = {}
    for name, candidate in [
        ("zero", np.zeros_like(f)),
        ("shift", np.roll(f, 1, axis=0)),
        ("constant", np.repeat(f[:, :1], len(truth), axis=1)),
    ]:
        controls[name] = dict(
            residual=residual(test, candidate, abstract),
            rank=int(np.linalg.matrix_rank(candidate)),
            positives=correct(
                predict(candidate, abstract)[:, managers], prediction[:, managers]
            ),
        )
    results["controls"] = controls
    # Remove the domain-membership action throughout, keeping issues as a probe.
    # Organization, unit and document are now indistinguishable sinks.
    reduced = [ops[[LEADS, MANAGES, ISSUES]] for ops, _, _ in donors]
    short_rules = discover([ops[:2] for ops in reduced])
    short_maps = [project(ops[:2], short_rules) for ops in reduced]
    smaller = induce(reduced, short_maps)
    short_f = project(test[:2], short_rules)
    short_prediction = smaller[2] @ short_f[:, managers[0]]
    candidates = np.all(short_f == short_prediction[:, None], axis=0)
    results["without_belongs"] = dict(
        rank=int(np.linalg.matrix_rank(short_f)),
        residual=residual(test[[LEADS, MANAGES, ISSUES]], short_f, smaller),
        candidates=int(candidates.sum()),
        roles=[ROLES[k] for k in sorted(set(truth[candidates]))],
    )
    assert candidates.sum() == 11 and results["without_belongs"]["residual"] == 0
    # Stop refinement one step early and ask for well-defined operators.
    try:
        induce(
            [row[0] for row in donors],
            [project(row[0][:ISSUES], rules[:1]) for row in donors],
        )
    except ValueError as exc:
        results["early_stop"] = str(exc)
    else:
        raise AssertionError("Expected a conflict after one round")
    assert [row["right"] for row in damage] == [5, 4, 3, 2, 1, 0]
    assert alternatives == hits == 120
    assert all(row["positives"] == 0 for row in controls.values())
    return results


if __name__ == "__main__":
    result = json.dumps(run(), indent=2)
    print(result)
    (HERE / "results.json").write_text(result + "\n")
