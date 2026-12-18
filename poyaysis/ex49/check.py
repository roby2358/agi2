"""Independent synthetic teachers. Only the teacher sees the intended scope."""

from collections import Counter
from itertools import permutations
from ask import ALL, DATA, LABELS, choose, narrow, prompt, view

# Protocols operate directly on final event fields, without evaluating any grammar.
SCOPES = {"right applies": (1,), "left after right": (2,), "right after left": (1, 2)}


def teacher(scope, q):
    a, verb, _, b = q["words"]
    result = [a, verb.removesuffix("s"), b]
    for j in SCOPES[scope]:
        result[j] = q["changes"].get(result[j], result[j])
    return result


def trial(scope, pool, fields, verbose=False):
    remaining = ALL
    count = 0
    while len(remaining) > 1:
        query = choose(pool, remaining, fields)
        if query is None:
            break
        q, field = query
        answer = view(teacher(scope, q), field)
        if verbose:
            print(prompt(q, field), answer)
        remaining = narrow(remaining, q, field, answer)
        count += 1
    return remaining, count


if __name__ == "__main__":
    pool = DATA["probes"]
    ordinary = [dict(predictions=p, changes={}) for p in DATA["ordinary"]]
    assert choose(ordinary, ALL, [None, 1, 2]) is None
    assert choose(pool, ALL, [0]) is None
    for name, subset, fields in [
        ("ordinary", ordinary, [None]),
        ("recipient only", pool, [2]),
        ("one substitution", [q for q in pool if len(q["changes"]) <= 1], [None]),
        ("full", pool, [None]),
        ("fields", pool, [1, 2]),
    ]:
        print(name)
        for i, scope in enumerate(LABELS):
            remaining, n = trial(scope, subset, fields, name in ("full", "fields"))
            print(scope, remaining, n)
            assert i in remaining
            if name in ("full", "fields", "one substitution"):
                assert remaining == (i,)
    partitions = Counter(len(set(map(tuple, q["predictions"]))) for q in pool)
    print("partitions", partitions)
    random_hits = 0
    for q in pool:
        for i, scope in enumerate(LABELS):
            y = tuple(teacher(scope, q))
            random_hits += narrow(ALL, q, None, y) == (i,)
    print("random full", random_hits, len(pool) * 3)
    # Restrict the pool to each ordered participant pair in turn.
    for a, b in permutations(["Ishmael", "Starbuck", "Ahab"], 2):
        sub = [q for q in pool if q["words"][0] == a and q["words"][-1] == b]
        for i, scope in enumerate(LABELS):
            for fields in [[None], [1, 2]]:
                r, n = trial(scope, sub, fields)
                assert r == (i,) and n <= len(fields)
    print("restricted pools passed")
    q, field = choose(pool, ALL, [None])
    assert not narrow(ALL, q, field, ("unexpected", "event", "here"))

    for scope in LABELS:
        (winner,), _ = trial(scope, pool, [1, 2])
        hits = sum(
            q["predictions"][winner] == teacher(scope, q) for q in DATA["transfer"]
        )
        print(scope, "transfer", hits)
        assert hits == len(DATA["transfer"])
        other = LABELS[(winner + 1) % len(LABELS)]
        assert not any(
            q["predictions"][winner] == teacher(other, q) for q in DATA["transfer"]
        )
