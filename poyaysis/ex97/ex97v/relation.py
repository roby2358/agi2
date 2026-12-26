"""Test Q A_source = A_target K with independently permuted rows and columns."""

from itertools import product, combinations
import numpy as np
from witness import NAMES, OUTSIDE, attention, compile_head

HEAD = compile_head()
PERMS = [np.eye(2), np.eye(2)[::-1]]
FIELDS = ["first", "second", "last", "after_the", "before_action"]
ACTS = {"heard", "saw", "felt", "hear", "see"}


def events(pair, kind):
    a, b = pair
    return {
        "plain": [f"the {a} heard the birds", f"the {b} saw the birds"],
        "rain": [f"the {a} heard the rain", f"the {b} felt the rain"],
        "modal": [f"the {a} could hear the birds", f"the {b} could see the birds"],
        "front": [f"once the {a} heard the rain", f"once the {b} felt the rain"],
        "combined": [
            f"once the {a} could hear the birds",
            f"once the {b} could see the birds",
        ],
        "distractor": [
            f"after the rain the {a} heard the birds",
            f"after the rain the {b} saw the birds",
        ],
        "changed": [f"the {a} saw the birds", f"the {b} heard the birds"],
    }[kind]


def field(event, name):
    w = event.split()
    if name == "before_action":
        return w[next(i for i, t in enumerate(w) if t in ACTS) - 1]
    return w[
        {"first": 0, "second": 1, "last": -1, "after_the": w.index("the") + 1}[name]
    ]


def read(queries, records, rule):
    if rule == "uniform":
        return np.full((2, 2), 0.5)
    if rule == "position":
        return np.eye(2)
    if rule == "literal":
        matches = np.array(
            [[float(q == field(r, "after_the")) for r in records] for q in queries]
        )
        matches[matches.sum(1) == 0] = 0.5
        return matches / matches.sum(1, keepdims=True)
    return attention(HEAD, queries, [field(r, rule) for r in records])


def arranged(pair, kind):
    for q, k in product(PERMS, repeat=2):
        yield q, k, [pair[i] for i in q.argmax(1)], [
            events(pair, kind)[i] for i in k.argmax(1)
        ]


def fit():
    # Supervised only by correct event indices. Ties use declared field order.
    losses = {}
    for rule in FIELDS:
        values = []
        for pair in [NAMES[:2], NAMES[2:4]]:
            for kind in ["plain", "front", "modal"]:
                for q, k, queries, records in arranged(pair, kind):
                    p = read(queries, records, rule)
                    values.extend(-np.log2(p[q @ k.T > 0]))
        losses[rule] = float(np.mean(values))
    return losses, min(losses, key=losses.get)


def assess(pairs, kind, rule):
    source = read(NAMES[:2], events(NAMES[:2], "plain"), rule)
    errors = []
    mass = []
    wins = []
    for pair in pairs:
        for q, k, queries, records in arranged(pair, kind):
            target = read(queries, records, rule)
            errors.append(
                np.linalg.norm(q @ source - target @ k) / np.linalg.norm(source)
            )
            correct = target[q @ k.T > 0]
            mass.extend(correct)
            wins.extend((correct > 0.5) + 0.5 * (correct == 0.5))
    return dict(
        pairs=len(pairs),
        rows=len(wins),
        mean_error=np.mean(errors),
        max_error=max(errors),
        mass=np.mean(mass),
        wins=np.mean(wins),
    )


def experiment():
    losses, selected = fit()
    known = list(combinations(NAMES[4:], 2))
    outside = list(combinations(OUTSIDE, 2))
    panels = {}
    for name, pairs, kind in [
        ("known", known, "plain"),
        ("verb", known, "rain"),
        ("modal", known, "modal"),
        ("front", known, "front"),
        ("outside", outside, "plain"),
        ("outside_front", outside, "front"),
        ("combined", known, "combined"),
        ("distractor", known, "distractor"),
    ]:
        panels[name] = {
            rule: assess(pairs, kind, rule)
            for rule in [
                selected,
                "second",
                "before_action",
                "uniform",
                "position",
                "literal",
            ]
        }
    before = read(NAMES[:2], events(NAMES[:2], "plain"), selected)
    after = read(NAMES[:2], events(NAMES[:2], "changed"), selected)
    return dict(
        losses=losses,
        selected=selected,
        panels=panels,
        action_swap=dict(
            attention_change=np.linalg.norm(before - after),
            hearing_mass_before=before[0, 0],
            hearing_mass_after=after[0, 1],
        ),
    )
