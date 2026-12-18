"""Exact partial assignments with a reversible, versioned evidence ledger."""

from itertools import product
from collections import defaultdict


def assignments(keys, values, fixed):
    free = sorted(set(keys) - fixed.keys())
    pool = sorted(set(values) - set(fixed.values()))
    for picks in product([None] + pool, repeat=len(free)):
        used = [p for p in picks if p is not None]
        if len(set(used)) == len(used):
            yield fixed | dict(zip(free, picks))


def population(source, roles, objects, verbs, anchors, labels):
    for nodes in assignments([b for _, b, _ in source], objects, anchors):
        for rel in assignments([v for v, _, _ in source], verbs, labels):
            for role in sorted(roles):
                edges = tuple(
                    ((role, rel[v], nodes[b]) if rel[v] and nodes[b] else None, w)
                    for v, b, w in source
                )
                yield (
                    role,
                    tuple(sorted(nodes.items())),
                    tuple(sorted(rel.items())),
                    edges,
                )


def rank(rows):
    best = {}
    for i, (name, s, c) in enumerate(rows):
        if name not in best or (s, c) > best[name][:2]:
            best[name] = (s, c, i)
    return sorted(best.items(), key=lambda x: (-x[1][0], x[0]))


def gap(r):
    return r[0][1][0] - r[1][1][0] if len(r) > 1 else 0


class Contest:
    def __init__(self, maps):
        self.maps = list(maps)
        self.index = defaultdict(set)
        self.ledger = {}
        self.history = []
        self.skipped = set()
        for i, m in enumerate(self.maps):
            for edge, w in m[-1]:
                if edge:
                    self.index[edge].add(i)
        self.rows = [self.score(i, {}) for i in range(len(self.maps))]

    def facts(self):
        f = defaultdict(set)
        for edge, sign in self.ledger.values():
            f[edge].add(sign)
        return {e: sum(signs) for e, signs in f.items()}

    def score(self, i, f):
        name, _, _, edges = self.maps[i]
        total = sum(w for e, w in edges)
        votes = [w * f.get(e, 0) for e, w in edges]
        return name, sum(votes) / total, sum(map(abs, votes)) / total

    def update(self, key, edge=None, sign=1):
        old = self.ledger.pop(key, None)
        if edge:
            self.ledger[key] = edge, sign
        elif not old:
            raise KeyError(key)
        self.skipped.clear()
        f = self.facts()
        changed = self.index.get(edge, set()) | (
            self.index.get(old[0], set()) if old else set()
        )
        for i in changed:
            self.rows[i] = self.score(i, f)
        assert self.rows == [self.score(i, f) for i in range(len(self.maps))]
        self.history.append(
            dict(
                event=[key, edge, sign],
                affected=sorted(changed),
                rows=self.rows.copy(),
                ranking=rank(self.rows),
            )
        )

    def questions(self):
        f = self.facts()
        options = []
        for e in sorted(self.index.keys() - f.keys() - self.skipped):
            branches = []
            for sign in (1, -1):
                rows = self.rows.copy()
                for i in self.index[e]:
                    rows[i] = self.score(i, f | {e: sign})
                branches.append(rank(rows))
            a, b = branches
            options.append(
                (
                    a[0][0] != b[0][0] and min(gap(a), gap(b)) > 0,
                    min(gap(a), gap(b)),
                    e,
                    branches,
                )
            )
        return sorted(options, key=lambda x: (-x[0], -x[1], x[2]))


source = [
    ("rules", "kingdom", 2),
    ("appoints", "governor", 1),
    ("commands", "guard", 1),
]
anchors = dict(kingdom="expedition", governor="coordinator", guard="watch")
labels = dict(rules="directs", appoints="appoints", commands="commands")
roles = ["captain", "scientist"]


def expedition(weights=source, diagnostic=True, dictionary=True):
    return Contest(
        population(
            weights,
            roles,
            anchors.values(),
            labels.values(),
            anchors if diagnostic else {"kingdom": "expedition"},
            labels if dictionary else {},
        )
    )


def report(c):
    r = rank(c.rows)
    if r[0][1][0] <= 0:
        return "No positive lead."
    status = (
        "Weak evidence"
        if r[0][1][0] < 0.5
        else "Close contest"
        if gap(r) <= 0.25
        else "Leader"
    )
    return (
        status
        + " — "
        + ", ".join(
            f"{n} {s:.2f} (coverage {cov:.2f})"
            for n, (s, cov, i) in r
            if len(r) < 4 or s >= r[2][1][0]
        )
        + f". Margin {gap(r):.2f}."
    )


def scoped(pairs, two_hops):
    # Score fixed source paths ending at assigned roles, including a shared suffix once.
    return Contest(
        [
            (
                role,
                (),
                (),
                [(e, 1) for e in dict.fromkeys(path[: 2 if two_hops else 1])],
            )
            for role, path in pairs
        ]
    )
