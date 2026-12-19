"""Common quotient of named families of partial functions, using column vectors."""

import numpy as np


def signature(operators, colors):
    """Missing action has color -1. A defined action takes its target's color."""
    if np.any(operators.sum(axis=1) > 1):
        raise ValueError("Expected at most one successor per action and source.")
    targets = (colors + 1) @ operators - 1
    return list(zip(colors, *targets))


def discover(domains):
    """Refine a single partition across all donor domains until stable."""
    colors = [np.zeros(ops.shape[-1], dtype=int) for ops in domains]
    rules = []
    n = 1
    while True:
        rows = [signature(ops, c) for ops, c in zip(domains, colors)]
        keys = sorted(set().union(*rows))
        if len(keys) == n:
            return rules
        rule = {key: i for i, key in enumerate(keys)}
        rules.append(rule)
        colors = [np.array([rule[k] for k in domain]) for domain in rows]
        n = len(keys)


def project(operators, rules):
    """Apply frozen signatures. Decline unfamiliar structure."""
    colors = np.zeros(operators.shape[-1], dtype=int)
    for rule in rules:
        rows = signature(operators, colors)
        if any(key not in rule for key in rows):
            raise ValueError("Unseen transition signature")
        colors = np.array([rule[key] for key in rows])
    size = len(rules[-1]) if rules else 1
    return np.eye(size, dtype=int)[:, colors]


def induce(domains, maps):
    """A quotient exists iff images of every representative agree."""
    width = maps[0].shape[0]
    abstract = np.zeros((len(domains[0]), width, width), dtype=int)
    for mapping in maps:
        if not mapping.any(axis=1).all():
            raise ValueError("Map misses an abstract role")
    for role in range(width):
        representatives = np.concatenate(
            [(f @ ops)[:, :, f[role] == 1] for ops, f in zip(domains, maps)], axis=2
        )
        if np.any(representatives != representatives[:, :, :1]):
            raise ValueError("Representatives disagree")
        abstract[:, :, role] = representatives[:, :, 0]
    return abstract


def residual(ops, f, abstract):
    return float(np.linalg.norm(f @ ops - abstract @ f))
