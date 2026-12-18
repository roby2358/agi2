"""Fresh-process comparison with strict matching, loose matching, and ex04."""

from collections import Counter
from itertools import product
import numpy as np
from discover import load, apply, select
from probe import Atom, Slash, tree, pairs, oracle, vector


def compatible(t):
    if isinstance(t, str):
        return "NP" if t == "N" else t
    return [t[0], compatible(t[1]), compatible(t[2])]


def check(examples, normalize=False):
    tally = Counter()
    worst = 0
    for a, b, c in examples:
        left, right = tree(a), tree(b)
        if normalize:
            left, right = compatible(left), compatible(right)
        i = select(rules, left, right)
        loose = select(rules, left, right, True)
        tally["total"] += 1
        if c is None:
            tally["reject"] += 1
            tally["false_accept"] += i is not None
            tally["loose_false_accept"] += loose is not None
        elif i is None:
            tally["miss"] += 1
            if tally["miss"] == 1:
                print("miss", a, b, c)
        else:
            x, y, z = [vector(t).numpy().reshape(7, -1) for t in (a, b, c)]
            out = apply(heads, i, x, y)
            worst = max(worst, float(np.max(np.abs(out - z))))
            tally["correct"] += np.array_equal(np.rint(out), z)
            tally["wrong"] += not np.array_equal(np.rint(out), z)
    print(tally, "max error", worst)
    assert not tally["wrong"] and not tally["false_accept"]
    return tally


def deeper():
    atoms = list(map(Atom, ["S", "NP", "PP"]))
    compounds = [Slash(a, d, b) for a, d, b in product(atoms, ("/", "\\"), atoms)]
    for x, y in product(compounds, repeat=2):
        for a, b in [(Slash(x, "/", y), y), (y, Slash(x, "\\", y))]:
            yield a, b, oracle(a, b)
    for x, y, z in product(compounds, atoms, compounds):
        a, b = Slash(x, "/", y), Slash(y, "/", z)
        yield a, b, oracle(a, b)


if __name__ == "__main__":
    rules, heads = load()
    held = list(pairs("S NP N PP"))
    basic = check(held)
    fixed = check(held, True)
    assert fixed["correct"] == 144 and not fixed["miss"]
    deep = check(deeper())
    assert basic["correct"] == 96 and deep["correct"] == deep["total"]
