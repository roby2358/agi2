"""Test the commuting law for partial binary operations on disjoint alphabets."""

from itertools import permutations, product
from discover import load, select, matches

rules, _ = load()
source = "AUX WH NEG MOD".split()
target = "S NP N PP".split()


def substitute(tree, env):
    if not isinstance(tree, list):
        return env[tree]
    return [tree[0], substitute(tree[1], env), substitute(tree[2], env)]


def combine(a, b):
    i = select(rules, a, b)
    if i is None:
        return None
    left, right, out = rules[i]
    env = {}
    assert matches(left, a, env) and matches(right, b, env)
    return substitute(out, env)


categories = source + [[d, x, y] for d, x, y in product(("/", "\\"), source, source)]
rows = [(a, b, combine(a, b)) for a, b in product(categories, repeat=2)]


def score(mapping):
    ok = extra = 0
    for a, b, c in rows:
        value = combine(substitute(a, mapping), substitute(b, mapping))
        if c is None:
            extra += value is not None
        else:
            ok += value == substitute(c, mapping)
    return ok, extra


if __name__ == "__main__":
    candidates = [dict(zip(source, p)) for p in permutations(target)]
    valid = [m for m in candidates if score(m) == (96, 0)]
    print("bijections", len(valid))
    assert len(valid) == 24
    for key, value in zip(source, target):
        valid = [m for m in valid if m[key] == value]
        print("anchor", key, value, len(valid))
    collapsed = score(dict.fromkeys(source, "S"))
    print("collapse", collapsed)
    assert collapsed == (96, 288)
