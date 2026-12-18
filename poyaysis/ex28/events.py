from pathlib import Path
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex27"))
from spans import chunk

bank = json.loads(
    (Path(__file__).resolve().parents[1] / "ex27/groups.json").read_text()
)


def learn(pairs):
    rows = [(chunk(a, bank), chunk(b, bank)) for a, b in pairs]
    fixed = {
        i: col[0]
        for i, col in enumerate(zip(*(b for a, b in rows)))
        if len(set(col)) == 1
    }
    order = []
    for i, col in enumerate(zip(*(a for a, b in rows))):
        for j, other in enumerate(zip(*(b for a, b in rows))):
            if j in fixed:
                continue
            for x, y in [("", ""), ("s", "ed")]:
                if all(
                    u.endswith(x)
                    and v.endswith(y)
                    and u.removesuffix(x) == v.removesuffix(y)
                    for u, v in zip(col, other)
                ):
                    order.append([i, j, x, y])
    return (
        dict(fixed={str(k): v for k, v in fixed.items()}, order=order)
        if len(order) == len(rows[0][0]) and len(set(r[1] for r in order)) == len(order)
        else None
    )


def read(line, model, groups):
    w = chunk(line, groups)
    if len(w) == 3 and w[1].endswith("s"):
        return w
    if (
        not model
        or len(w) != len(model["order"]) + len(model["fixed"])
        or any(w[int(i)] != s for i, s in model["fixed"].items())
    ):
        return
    out = [None] * len(model["order"])
    for i, j, x, y in model["order"]:
        if not w[j].endswith(y):
            return
        out[i] = w[j].removesuffix(y) + x
    return out


if __name__ == "__main__":
    from itertools import permutations

    def pair(a, b, v):
        return f"{a} {v}s {b}", f"{b} is {v}ed by {a}"

    pairs = [pair(a, b, v) for a, b in permutations(bank, 2) for v in ["help", "call"]]
    model = learn(pairs)
    print(model)
    assert (
        learn([(a, pairs[(i + 7) % len(pairs)][1]) for i, (a, b) in enumerate(pairs)])
        is None
    )
    Path("operator.json").write_text(json.dumps(model) + "\n")
    for label, a, v in [
        ("seen", "guard", "call"),
        ("verb", "guard", "greet"),
        ("long", "chief navigator", "call"),
        ("order", "guard", "call"),
    ]:
        totals = [0] * 3
        for b in bank:
            if b == a:
                continue
            active, p = pair(a, b, v)
            variants = [p, pair(b, a, v)[1], p.replace(" is ", " is never ")]
            for i, line in enumerate(variants):
                if label == "order":
                    line = "by " + line.split(" by ")[1] + " " + line.split(" by ")[0]
                totals[i] += read(active, model, bank) == read(line, model, bank)
                perm = json.loads(Path("../ex21/results.json").read_text())["compiled"][
                    "permutation"
                ]
                slots = [[b, v, a, True], [a, v, b, True], [b, v, a, False]][i]
                assert ([slots[k] for k in perm] == [a, v, b, True]) == (i == 0)
        print(label, totals)
