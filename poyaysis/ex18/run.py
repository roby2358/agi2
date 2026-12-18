"""Versioned updates on a fixed vocabulary, including a composed dependent."""

from pathlib import Path
import sys, json, time, statistics
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex17"))
from bank import Bank, kingdom, pack, fleet
from align import fit, search

# A new rival can take over a previously unused slot.
src = kingdom + [("king", "appoints", "governor")]
rival = ("wolf", "leads", "pack")
key = ("wolf", "appoints", "beta")
versions = [pack, pack + [rival], pack + [rival, key], pack + [rival], pack]


def align(graph):
    anchor = {"kingdom": "pack"}
    candidates = search(src, graph, anchor)
    if len(candidates) != 1:
        return None
    return fit(
        candidates[0],
        ["king", "kingdom", "governor", "province"],
        ["alpha", "wolf", "beta", "group", "pack"],
        anchor,
    )[0]


def run(policy):
    b = Bank()
    b.acquire("independent", kingdom, fleet)
    fixed = b.entries["independent"][0]
    names = ["alpha", "beta", "group", "pack", "wolf"]
    # A second, fixed map makes the downstream effect observable.
    aliases = ["first", "second", "unit", "whole", "alternate"]
    b.install("out", np.eye(5), names, aliases)
    x = sorted(["king", "kingdom", "governor", "province"])
    timeline = []
    base = None
    for i, graph in enumerate(versions):
        f = align(graph)
        t = time.perf_counter_ns()
        for k in ("dependent", "delta"):
            b.entries.pop(k, None)
        if i == 0:
            base = f.copy()
        if f is None:
            if policy == "retire":
                b.entries.pop("live", None)
            response = downstream = None
        else:
            if policy == "delta" and i != 0:
                diff = f - base
                if np.linalg.norm(diff) > 1e-10:
                    b.install("delta", diff, x, names)
            else:
                b.install("live", f, x, names)
            ops = [b.entries[k][0] for k in ("live", "delta") if k in b.entries]
            effective = sum(m.ov().sum(0) for m in ops)
            assert np.allclose(effective, f)
            b.install(
                "dependent", b.entries["out"][0].ov().sum(0) @ effective, x, aliases
            )
            data = np.eye(5)[x.index("king")][None, None]
            z = sum(
                m.forward(data, np.array([[0]]), np.array([0]), hard=True)[0]
                for m in ops
            )
            response = names[z.argmax()]
            downstream = b.query("dependent", "king")
        elapsed = (time.perf_counter_ns() - t) / 1000
        assert (
            b.entries["independent"][0] is fixed
            and b.query("independent", "king") == "admiral"
        )
        timeline.append(
            dict(
                answer=response,
                dependent=downstream,
                us=elapsed,
                bytes=sum(
                    a.nbytes for m, _, _ in b.entries.values() for a in m.w.values()
                ),
                installed=list(b.entries),
            )
        )
    assert [r["answer"] for r in timeline] == ["alpha", None, "wolf", None, "alpha"]
    assert [r["dependent"] for r in timeline] == [
        "first",
        None,
        "alternate",
        None,
        "first",
    ]
    return timeline


results = {}
for p in ("replace", "delta", "retire"):
    runs = [run(p) for _ in range(31)]
    timeline = runs[0]
    for i, event in enumerate(timeline):
        event["us"] = round(statistics.median(r[i]["us"] for r in runs), 2)
    results[p] = timeline
    print(p, [(r["us"], r["bytes"]) for r in timeline])
Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
