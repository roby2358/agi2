import json, sys, random, math
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from contest import Contest, expedition, source, rank, labels, anchors, gap
from chat import chat, replies

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex15"))
from align import mapped, gram, search
import numpy as np

events = [
    ("captain", "directs", "expedition"),
    ("scientist", "directs", "expedition"),
    ("captain", "appoints", "coordinator"),
    ("scientist", "commands", "watch"),
    ("captain", "commands", "watch"),
    ("scientist", "appoints", "coordinator"),
]


def checks():
    trials = []
    for c in (
        expedition(),
        expedition([(v, b, 1) for v, b, w in source]),
        expedition(diagnostic=False),
        expedition(diagnostic=False, dictionary=False),
    ):
        for i, e in enumerate(events):
            c.update(i, e, -1 if i == 4 else 1)
            if i == 3:
                branches = c.questions()
        for i in (5, 4, 3):
            c.update(i)
        trials.append(
            dict(
                population=len(c.maps),
                history=c.history,
                branches=branches,
                maps=c.maps,
            )
        )
    assert [[x[1] * 4 for x in h["rows"]] for h in trials[0]["history"][1:]] == [
        [2, 2],
        [3, 2],
        [3, 3],
        [2, 3],
        [2, 4],
        [2, 3],
        [3, 3],
        [3, 2],
    ]
    c = expedition()
    for i in (2, 0, 1):
        c.update(i, events[i])
    assert c.rows == trials[0]["history"][-1]["rows"]
    c.update(3, events[0])
    assert c.rows[0][1] == 0.75
    c.update(4, events[0], -1)
    assert c.facts()[events[0]] == 0
    c.update(4)
    assert c.rows[0][1] == 0.75
    c.update(3, events[2], -1)
    assert c.rows[0][1] == 0.5
    return trials


def paths():
    # Edges are (source,target,positive support,underlying assertion IDs).
    edges = [
        ("king", "ceo", 0.90, ["a"]),
        ("ceo", "captain", 0.85, ["b"]),
        ("king", "captain", 0.65, ["c"]),
        ("king", "admiral", 0.8, ["a"]),
        ("admiral", "captain", 0.9, ["d"]),
    ]

    def routes(edges):
        out = {}

        def visit(path, scores, refs):
            if path[-1] == "captain":
                out["/".join(path)] = [math.prod(scores), min(scores), sorted(refs)]
            elif len(scores) < 3:
                for a, b, s, r in edges:
                    if path[-1] == a and b not in path:
                        visit(path + [b], scores + [s], refs.union(r))

        visit(["king"], [], set())
        return out

    assert routes(edges) == routes(edges + edges + [("ceo", "king", 1, ["a"])])
    return routes(edges)


def active(seed, policy):
    rng = random.Random(seed)
    c = expedition()
    # Both lead in the full world. Reveal two randomly selected observations.
    truth = [
        1,
        1,
        rng.choice([-1, 1]),
        rng.choice([-1, 1]),
        rng.choice([-1, 1]),
        rng.choice([-1, 1]),
    ]
    order = rng.sample(range(6), 6)
    for i in order[:2]:
        c.update(i, events[i], truth[i])
    full = expedition()
    for i, e in enumerate(events):
        full.update(i, e, truth[i])

    def winners(x):
        best = max(s for n, s, k in x.rows)
        return {n for n, s, k in x.rows if s == best}

    steps = []
    for t in range(4):
        opts = c.questions()
        e = {
            "active": opts[0][2],
            "first": min(x[2] for x in opts),
            "random": rng.choice(opts)[2],
        }[policy]
        i = events.index(e)
        steps.append(dict(chosen=e, branches=opts))
        c.update(i, e, truth[i])
        if gap(rank(c.rows)) > 0.25:
            break
    return dict(
        truth=truth, initial=order[:2], steps=steps, correct=winners(c) == winners(full)
    )


def world(seed):
    rng = random.Random(seed)
    # Discovery is a uniquely labelled star. Validation and test are independent
    # draws of duties with a shared candidate-specific preservation rate.
    eye = np.eye(5)
    train = np.stack([np.outer(x, eye[0]) for x in eye[1:]])
    train = np.concatenate((train, train.transpose(0, 2, 1)))
    runs = []
    for p in rng.sample([0.9, 0.65, 0.4, 0.15], 4):
        perm = rng.sample(range(5), 5)
        P = eye[perm].T
        y = P @ train @ P.T
        f = mapped(eye[:1], P[:, 0][None], gram(train, y))
        assert np.array_equal(f.argmax(0), perm)
        validation = []
        for i in range(1, 5):
            # A mismatch can be an extra endpoint or a replacement.
            expected = {perm[i]}
            other = rng.choice(sorted(set(perm[1:]) - expected))
            observed = (
                expected
                if rng.random() < p
                else ({other} if rng.random() < 0.5 else expected | {other})
            )
            x = np.outer(eye[i], eye[0])
            z = np.outer(eye[sorted(observed)].sum(0), P[:, 0])
            a, b = f @ x[:, 0], z @ f[:, 0]
            r = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b)))
            validation.append(
                [sorted(observed), int(perm[i] in observed), math.exp(-r)]
            )
        runs.append(
            dict(
                permutation=perm,
                F=f.tolist(),
                anchor_error=float(np.linalg.norm(f[:, 0] - P[:, 0])),
                validation=validation,
                count=sum(v[1] for v in validation),
                exact=sum(v[1] and len(v[0]) == 1 for v in validation),
                geometry=mean(v[2] for v in validation),
                test=int(rng.random() < p),
            )
        )
    return runs


def metrics(worlds):
    stats = {}
    for key in ("random", "count", "exact", "geometry", "combined"):
        rows = []
        for i, ws in enumerate(worlds):

            def score(w):
                if key == "random":
                    return (0,)
                if key == "combined":
                    return (w["count"], round(w["geometry"], 6))
                return (round(w[key], 6),)

            order = sorted(ws, key=score, reverse=True)
            hits = [j + 1 for j, w in enumerate(order) if w["test"]]
            rows.append(
                [
                    order[0]["test"],
                    int(any(j <= 3 for j in hits)),
                    1 / min(hits) if hits else 0,
                    int(score(order[0]) == score(order[1])),
                ]
            )
        stats[key] = [[mean(x), stdev(x) / len(x) ** 0.5] for x in zip(*rows)]
    return stats


def main():
    start = perf_counter()
    trials = checks()
    routes = paths()
    worlds = [world(i) for i in range(30)]
    q = {k: [active(i, k) for i in range(30)] for k in ("active", "random", "first")}
    transcript = list(replies(Path(__file__).with_name("example.txt").read_text().splitlines()))
    assert "captain 0.75" in transcript[-1]
    controls = {}
    for scope in ["delegates", "imprisons"]:
        e = ("ceo", scope, "employee")
        c = Contest([("ceo", (), (), [(e, 1)])])
        controls[scope] = [c.rows.copy()]
        for sign in (1, -1):
            c.update(1, e, sign)
            controls[scope].append(c.rows.copy())
    from contest import scoped

    pairs = [
        (r, [(r, "runs", d), (d, "in", "group")]) for r, d in [("x", "a"), ("y", "b")]
    ]
    for depth in (1, 2):
        c = scoped(pairs, depth == 2)
        for i, e in enumerate([pairs[0][1][0], *pairs[1][1]]):
            c.update(i, e)
        assert gap(rank(c.rows)) == (depth - 1) * 0.5
    # Compare matched positives to ex15's maximum common-edge search.
    left = [("king", v, b) for v, b, _ in source]
    best = search(
        left,
        [
            ("captain", "rules", "expedition"),
            ("scientist", "rules", "expedition"),
            *events[2:4],
        ],
        anchors,
    )
    assert {m["nodes"]["king"] for m in best} == {"scientist", "captain"}
    stats = metrics(worlds)
    print(stats)
    print(
        {
            k: (mean(len(a["steps"]) for a in v), sum(a["correct"] for a in v))
            for k, v in q.items()
        }
    )
    print([t["population"] for t in trials], perf_counter() - start)
    Path("results.json").write_text(
        json.dumps(
            dict(
                trials=trials,
                worlds=worlds,
                questions=q,
                stats=stats,
                routes=routes,
                scope=controls,
                transcript=transcript,
            ),
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    if "--chat" in sys.argv:
        chat()
    else:
        main()
