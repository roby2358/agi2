"""Transfer a before/after difference into a separate hypothetical graph."""

import sys, json
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex17"))
from bank import kingdom, pack, discover
import numpy as np

f, x, y = discover(kingdom, pack)
assert f.shape == (4, 4)


def move(e):
    a, v, b = e

    def translate(n):
        z = f[:, x.index(n)]
        assert z.max() > 0.9
        return y[z.argmax()]

    return translate(a), {"rules": "leads"}.get(v, v), translate(b)


report = ("governor", "reports", "king")
assert move(report) == ("beta", "reports", "alpha")
before = set(kingdom)
after = before - {kingdom[0]} | {("governor", "rules", "kingdom")}
remove = set(map(move, before - after))
add = set(map(move, after - before))
current = set(pack)
candidate = (current - remove) | add
assert current == set(pack)


def leader(g):
    return sorted(a for a, v, b in g if v == "leads")


def trial(actual, visible, denied):
    # Eligibility is observable before the departure. The elected role is hidden.
    info = {(actual, "procedure", "pack")} if visible else set()
    if denied:
        info.add(("beta", "ineligible", "pack"))
    gold = set(pack) - {pack[0]}
    if actual == "deputy":
        gold.add(("beta", "leads", "pack"))
    if actual == "election":
        gold.add(("delegate", "leads", "pack"))
    snapshot = set(info)
    advise = (
        leader(candidate)
        if ("deputy", "procedure", "pack") in info
        and ("beta", "ineligible", "pack") not in info
        else None
    )
    assert info == snapshot and current == set(pack)
    return dict(
        actual=actual,
        observed=sorted(info),
        expected=leader(gold),
        always=leader(candidate),
        guarded=advise,
    )


trials = [
    trial(a, v, False)
    for a, v in product(["deputy", "election", "vacancy"], [True, False])
]
assert sum(t["always"] == t["expected"] for t in trials) == 2
assert [t["guarded"] for t in trials if t["guarded"] is not None] == [["beta"]]
conflict = trial("deputy", True, True)
assert conflict["guarded"] is None
# Compare a supported prediction with a wrong entity map.
assert y[(f[:, x.index("governor")].argmax() + 1) % 4] != "beta"
Path("results.json").write_text(
    json.dumps(
        dict(
            source=x,
            target=y,
            F=f.tolist(),
            proposal=move(report),
            remove=sorted(remove),
            add=sorted(add),
            trials=trials,
            conflict=conflict,
        ),
        indent=2,
    )
    + "\n"
)
print(remove, add)
