"""Controlled systems with a common relational vocabulary."""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np

DOMAINS = {
    "biology": "cell organ organism ecosystem neuron colony tissue genome immune-system forest reef microbiome",
    "government": "council ministry parliament court agency municipality treasury embassy state federation senate cabinet",
    "computing": "process kernel network database cache scheduler compiler filesystem cluster server protocol router",
    "economics": "market bank exchange factory household firm auction fund supply-chain cooperative port currency",
    "language": "phoneme morpheme word phrase sentence grammar dialect lexicon dialogue narrative alphabet discourse",
    "engineering": "pump circuit engine bridge turbine gearbox robot sensor-array grid reactor vehicle satellite",
    "society": "family school guild community union hospital city club team university newsroom library",
}
# Each slot stands for a distinct local entity linked to the system by that verb.
CUES = ["contains", "signals", "stores", "exchanges", "senses", "transforms"]
LAYER = [
    ("regulates", "contains", "signals", "directs"),
    ("buffers", "stores", "exchanges", "supplies"),
    ("monitors", "signals", "senses", "reads"),
    ("converts", "exchanges", "transforms", "feeds"),
    ("indexes", "contains", "stores", "locates"),
    ("adapts", "senses", "transforms", "adjusts"),
    ("audits", "regulates", "monitors", "checks"),
    ("allocates", "buffers", "indexes", "routes"),
    ("coordinates", "converts", "adapts", "synchronizes"),
    ("balances", "regulates", "buffers", "limits"),
    ("repairs", "audits", "adapts", "restores"),
    ("plans", "balances", "coordinates", "schedules"),
]


def edge(role, verb, target):
    return f"{role} {verb} {target}"


# Local terms are renderings, never rule inputs. Order follows CUES then LAYER.
TERMS = {
    "biology": "membrane messenger vacuole channel receptor enzyme repressor reservoir observer catalyst marker adaptation checkpoint transporter pathway homeostat repair-complex developmental-program",
    "government": "district notice archive trade census service regulator reserve inspector agency registry amendment auditor budget-office cabinet commission ombudsman planning-office",
    "computing": "container message memory socket sensor processor controller cache monitor compiler index optimizer verifier scheduler orchestrator load-balancer debugger planner",
    "economics": "firm price inventory market survey production regulator stockpile analyst factory catalog innovation auditor distributor exchange central-bank insurer strategy",
    "language": "phrase utterance lexicon dialogue listener translation grammar redundancy parser translator dictionary accommodation editor retrieval discourse turn-taking correction outline",
    "engineering": "housing signal tank valve sensor motor controller accumulator gauge converter address feedback diagnostic manifold linkage governor maintenance program",
    "society": "community announcement library trade witness workshop council commons watchdog school directory reform committee charity association mediator clinic agenda",
}


def render(name, facts):
    domain = name.split("/")[0]
    labels = dict(zip(CUES + [x[0] for x in LAYER], TERMS[domain].split(), strict=True))

    def translate(x):
        parts = x.split()
        if len(parts) == 1:
            return name + " " + x + " " + labels[x]
        a, v, b = parts
        return labels[a] + " " + v + " " + labels[b]

    return [translate(x) for x in sorted(facts)]


def world(seed, exceptions=False):
    rng = np.random.default_rng(seed)
    names = []
    donors = []
    seen = []
    truth = []
    absent = []
    kinds = []
    for domain, systems in DOMAINS.items():
        for name in systems.split():
            for variant in range(16):
                # Different domains favor different pairs of primitive functions.
                shift = list(DOMAINS).index(domain)
                row = {
                    x
                    for j, x in enumerate(CUES)
                    if rng.random() < (0.78 if (j - shift) % 6 < 2 else 0.57)
                }
                kind = variant % 4 if exceptions else 0
                if kind == 1:
                    row.add("decentralized")
                if kind == 2:
                    row.add("broadcast")
                veto = set()
                for role, a, b, verb in LAYER:
                    if {a, b} <= row:
                        facts = {role, edge(role, verb, a)}
                        if (
                            (kind == 1 and role == "regulates")
                            or (kind == 2 and role == "monitors")
                            or (kind == 3 and role == "buffers")
                        ):
                            veto.update(facts)
                        else:
                            row.update(facts)
                # Variable disclosure by domain. Primitive evidence always visible.
                visible = {x for x in row if x in CUES + ["decentralized", "broadcast"]}
                for x in sorted(row - visible):
                    if " " not in x and rng.random() < 0.06 + 0.04 * list(
                        DOMAINS
                    ).index(domain):
                        visible.add(x)
                if variant < 8:
                    donors.append(row)
                else:
                    names.append(f"{domain}/{name}/{variant}")
                    seen.append(visible)
                    truth.append(row)
                    absent.append(veto)
                    kinds.append(kind)
    return names, donors, seen, truth, absent, kinds


def bodies(row):
    slots = sorted(x for x in row if " " not in x)
    for n in (1, 2):
        yield from combinations(slots, n)


def learn(rows, threshold=0.78, minimum=24):
    counts = Counter()
    hits = defaultdict(Counter)
    for row in rows:
        for body in bodies(row):
            counts[body] += 1
            hits[body].update(row - set(body))
    rules = defaultdict(list)
    for body, n in counts.items():
        if n < minimum:
            continue
        for fact, k in hits[body].items():
            if k / n >= threshold:
                rules[body].append((fact, k / n, n))
    return rules


def propose(row, rules, conditional=None):
    best = {}
    for body in bodies(row):
        for fact, p, n in rules.get(body, []):
            if fact in row:
                continue
            if conditional is not None and any(
                # Learn contextual counterexamples from complete reference systems.
                q < 0.25 and m >= 10
                for q, m in (
                    conditional(body, x, fact) for x in row - set(body) if " " not in x
                )
            ):
                continue
            best[fact] = max(best.get(fact, ()), (p, n, body))
    # A relation needs both endpoints in the updated system.
    nodes = row | best.keys()
    return {
        x: v for x, v in best.items() if " " not in x or set(x.split()[::2]) <= nodes
    }


def boundary(donors):
    @lru_cache(None)
    def conditional(body, x, fact):
        subset = [r for r in donors if set(body + (x,)) <= r]
        return sum(fact in r for r in subset) / max(1, len(subset)), len(subset)

    return conditional


def evaluate(pred, seen, truth):
    tp = sum(len(p & (t - s)) for p, s, t in zip(pred, seen, truth))
    count = sum(map(len, pred))
    total = sum(len(t - s) for t, s in zip(truth, seen))
    return count, tp, tp / max(1, count), tp / max(1, total)


def encode(rows, vocab):
    return np.array([[float(x in row) for x in vocab] for row in rows])


def train(donors, seen, pred, smooth=False, rank=10):
    """Rank-constrained least squares with optional graph Laplacian penalty."""
    vocab = sorted(set.union(*donors))
    a = encode(donors + seen, vocab)
    a[len(donors) :] += 0.85 * encode(pred, vocab)
    if smooth:
        # Connect each target to complete systems containing the same cues.
        mask = np.array([v in CUES for v in vocab])
        x = a[:, mask]
        w = x[len(donors) :] @ x[: len(donors)].T
        w = (w == x[len(donors) :].sum(1)[:, None]).astype(float)
        w /= np.maximum(1, w.sum(1, keepdims=True))
        affinity = np.block(
            [
                [np.zeros((len(donors), len(donors))), w.T],
                [w, np.zeros((len(seen), len(seen)))],
            ]
        )
        l = np.linalg.cholesky(np.eye(len(a)) + np.diag(affinity.sum(1)) - affinity)
        a = np.linalg.solve(l, a)
    u, s, v = np.linalg.svd(a, full_matrices=False)
    z = u[:, :rank] * s[:rank]
    if smooth:
        z = np.linalg.solve(l.T, z)
    return vocab, (z @ v[:rank])[len(donors) :], z
