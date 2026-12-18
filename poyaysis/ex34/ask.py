from itertools import product
from functools import lru_cache
import random, json, sys
from pathlib import Path

# alternatives, evidence signatures and downstream outcomes
patterns = ["00001", "01001", "10010", "11010", "10101", "11100"]
answers = "AABBCC"
prior = [7, 5, 4, 3, 2, 1]
unknown = [0.6, 0.2, 0.1, 0.3, 0.2]


def prob(i, j, x):
    return (
        unknown[j]
        if x == "?"
        else (1 - unknown[j]) * (0.9 if patterns[i][j] == x else 0.1)
    )


@lru_cache(None)
def weights(s):
    w = [float(v) for v in prior]
    for j, x in enumerate(s):
        if x != "-":
            for i in range(6):
                w[i] *= prob(i, j, x)
    return [v / sum(w) for v in w]


def outcome(s):
    return [sum(v for a, v in zip(answers, weights(s)) if a == k) for k in "ABC"]


def branches(s, j):
    for x in "01?":
        yield (
            sum(w * prob(i, j, x) for i, w in enumerate(weights(s))),
            s[:j] + x + s[j + 1 :],
        )


def value(s, j, depth):
    return sum(
        p
        * (
            max(outcome(t))
            if depth == 1
            else max(value(t, k, depth - 1) for k, x in enumerate(t) if x == "-")
        )
        for p, t in branches(s, j)
    )


def policy(s, mode):
    w = weights(s)
    a, b = sorted(range(6), key=w.__getitem__, reverse=True)[:2]

    def score(j):
        mass = sum(v for v, row in zip(w, patterns) if row[j] == "1")
        n = sum(row[j] == "1" for row in patterns)
        return {
            "margin": lambda: patterns[a][j] != patterns[b][j],
            "elimination": lambda: (1 - unknown[j]) * (mass * (6 - n) + (1 - mass) * n),
            "disagreement": lambda: mass * (1 - mass),
            "first": lambda: -j,
            "gain": lambda: value(s, j, 1),
            "optimal": lambda: value(s, j, s.count("-") - 3),
        }[mode]()

    return max([i for i, x in enumerate(s) if x == "-"], key=score)


start = "-----"
states = [start] + [t for j in range(5) for p, t in branches(start, j)]
path = Path("policy.json")
if "build" in sys.argv:
    path.write_text(json.dumps({s: policy(s, "optimal") for s in states}) + "\n")
table = json.loads(path.read_text())
assert all(table[s] == policy(s, "optimal") for s in states)
rng = random.Random(44)
for mode in [
    "first",
    "random",
    "margin",
    "elimination",
    "disagreement",
    "gain",
    "optimal",
]:
    totals = [0] * 5
    for seed in range(4000):
        gen = random.Random(seed)
        i = gen.choices(range(6), prior)[0]
        replies = [
            gen.choices("01?", [prob(i, j, x) for x in "01?"])[0] for j in range(5)
        ]
        s = start
        for step in range(2):
            j = (
                table[s]
                if mode == "optimal"
                else rng.choice([j for j, x in enumerate(s) if x == "-"])
                if mode == "random"
                else policy(s, mode)
            )
            s = s[:j] + replies[j] + s[j + 1 :]
        o = outcome(s)
        winners = {k for k, v in zip("ABC", o) if max(o) - v < 1e-10}
        good = winners == {answers[i]}
        for j, v in enumerate(
            [
                good,
                not good and max(o) >= 0.8,
                max(o) < 0.8,
                "?" in s,
                any(x in "01" and x != patterns[i][k] for k, x in enumerate(s)),
            ]
        ):
            totals[j] += v
    print(mode, totals)
print(table)
