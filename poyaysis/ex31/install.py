import json, sys
from pathlib import Path
from itertools import permutations
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex23"))
import replay


def solve(h, goal):
    d = goal - h.matrix(hard=True)
    r = h.w["readout"]
    x = h.values(True).T
    change = np.linalg.pinv(r) @ d @ np.linalg.pinv(x)
    if not np.allclose(r @ change @ x, d, atol=1e-10, rtol=0):
        raise ValueError("unreachable")
    u, s, v = np.linalg.svd(change, full_matrices=False)
    k = sum(s > 1e-10)
    return v[:k], u[:, :k] * s[:k]


def search(h, facts):
    return [
        p
        for p in permutations(h.dst)
        if all(p[h.src.index(x)] == y for x, y in facts.items())
    ]


def target(h, p):
    return np.eye(len(p))[:, [h.dst.index(y) for y in p]] * h.matrix(hard=True).max(0)


def main():
    heads = replay.load()
    base = {k: h.matrix(hard=True) for k, h in heads.items()}
    facts = {"group": "squadron", "pack": "fleet"}
    (key,) = [
        k
        for k, h in heads.items()
        if facts.keys() <= set(h.src) and set(facts.values()) <= set(h.dst)
    ]
    h = heads[key]
    choices = search(h, facts)
    assert len(choices) == 2
    x = next(x for i, x in enumerate(h.src) if len({p[i] for p in choices}) > 1)
    print(key, x, choices)
    for reply in ["admiral", "fleet", "officer"]:
        found = search(h, {**facts, x: reply})
        if not found:
            print(reply, "retire")
            continue
        goal = target(h, found[0])
        a, b = solve(h, goal)
        print(reply, len(a))
        if not len(a):
            continue
        np.savez("adapter.npz", A=a, B=b)
        Path("source.json").write_text(
            json.dumps(
                dict(
                    head=key,
                    facts=facts,
                    question=x,
                    answer=reply,
                    dependent="kingdom-fleet",
                )
            )
            + "\n"
        )
    with np.load("adapter.npz") as z:
        h.adapter = z["A"], z["B"]
    for rank in range(len(a) + 1):
        out = h.matrix(rank, True)
        print(rank, np.linalg.norm(out - goal), sum(out.argmax(0) == goal.argmax(0)))
    assert np.allclose(out, goal)
    for k, other in heads.items():
        assert np.array_equal(other.matrix(hard=True), base[k])

    def refresh():
        rank = len(h.adapter[0]) if h.adapter else 0
        return h.matrix(rank, True) @ heads["kingdom-pack"].matrix(hard=True)

    downstream = refresh()
    print("king now", heads["kingdom-fleet"].dst[downstream[:, 1].argmax()])
    assert not np.allclose(downstream, base["kingdom-fleet"])
    assert np.allclose(
        downstream,
        target(h, search(h, {**facts, x: "officer"})[0]) @ base["kingdom-pack"],
    )
    h.adapter = None
    assert any(np.allclose(target(h, p), base[key]) for p in search(h, facts))
    assert np.allclose(refresh(), base["kingdom-fleet"])
    bad = heads["leadership"]
    try:
        solve(bad, bad.matrix(hard=True) + np.eye(5)[-1:,].T @ np.eye(5)[-1:])
    except ValueError:
        print("blocked")
    else:
        raise AssertionError


if __name__ == "__main__":
    main()
