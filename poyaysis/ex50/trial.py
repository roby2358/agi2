"""Exercise live search, without supplying the selector with the intended role."""

import sys, random
from itertools import combinations, permutations
from collections import Counter
from ccg import ROOT

sys.path.insert(0, str(ROOT / "sota"))
from repl import Session
from constructions import MODEL, JOINS
from questions import split, attachments


def narrow(rows, hidden, policy):
    n = 0
    while len(rows) > 1:
        if policy == "source":
            rows = {k: r.keys() & {"guards"} for k, r in rows.items()}
        q = split(rows)
        if q is None:
            break
        key, group, _ = q
        if policy == "first":
            key = next(
                k
                for k in sorted(set.union(*(set(x) for x in rows.values())))
                if any(k not in r for r in rows.values())
            )
            group = {k for k, v in rows.items() if key in v}
        rows = {k: v for k, v in rows.items() if (k in group) == (hidden in group)}
        n += 1
    return n, len(rows)


if __name__ == "__main__":
    rng = random.Random(50)
    duties = list(
        combinations(["helps", "greets", "calls", "inspects", "owns", "follows"], 2)
    )
    stats = Counter()
    for trial in range(40):
        s = Session()
        s.respond("red | rover guards base.")
        names = "pilot scout sailor cook doctor captain".split()
        choices = rng.sample(duties, len(names))
        text = " ".join(
            f"{name} {v} item."
            for name, pair in zip(names, choices)
            for v in ("guards", *pair)
        )
        s.respond("blue | " + text)
        s.respond("Who in blue is like a rover?")
        rows = {k: r for score, k, r in s.last[-1] if score == s.last[-1][0][0]}
        assert set(rows) == set(names)
        for hidden in rows:
            for policy in ["source", "first", "gain"]:
                n, size = narrow(rows, hidden, policy)
                stats[policy, "questions"] += n
                stats[policy, "resolved"] += size == 1
    print(stats)
    assert split({"a": {"guards"}, "b": {"guards"}}) is None
    total = 0
    for a, b, c, d in permutations(
        ["king", "pilot", "queen", "princess", "chief navigator"], 4
    ):
        for passive in (False, True):
            tail = "is guarded by" if passive else "guards"
            text = f"{a} helps {b} who calls {c} and {tail} {d}"
            got = attachments(MODEL, JOINS, text)
            expected = {
                (
                    (a, "help", b),
                    (b, "call", c),
                    (d, "guard", x) if passive else (x, "guard", d),
                )
                for x in (a, b)
            }
            assert got == expected
            total += 1
    print(total, "two-reading inputs")
