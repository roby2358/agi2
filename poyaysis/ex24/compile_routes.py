"""Compile the route weights independently of the donor assertions."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from landscape import ROOT, collect, make

sys.path.insert(0, str(ROOT / "ex14"))
from compiler import compile_maps


def scores(routes, slots):
    return np.array(
        [
            max((s for s, p in routes["endpoints"].get(name, [])), default=0)
            for name in slots
        ]
    )


def build(size, seed, case):
    s, cs = make(size, seed)
    facts = cs[case]["facts"]
    slots = sorted(facts)
    base = s.routes()
    r = collect(base, facts)
    assert len(r) >= 2
    # Signed answers are provided only to the replay. No response label enters the heads.
    key = r[0][2][-1]
    unaffected = next(x for x in slots if x != key and x in base["endpoints"])
    # Distinct source assertions are columns, retained alternatives are read separately.
    f = scores(base, slots)
    t = time.perf_counter()
    model = compile_maps(
        [np.diag(f)], [], np.eye(len(f)), np.eye(len(f)), width=2, addresses=2
    )
    compile_ms = (time.perf_counter() - t) * 1e3
    winner = slots.index(key)
    raw = np.ones(len(f))
    records = []
    for label, value in [("initial", 1.0), ("deny", -1.0), ("retract", 1.0)]:
        raw[winner] = value
        # Masking a terminal claim changes its vote but leaves all role edges intact.
        new, _ = make(size, seed)
        fresh = scores(new.routes(), slots) * raw
        assert np.allclose(fresh, f * raw)
        assert fresh[slots.index(unaffected)] == f[slots.index(unaffected)]
        records.append(dict(event=label, input=raw.tolist(), expected=fresh.tolist()))
    # Multiplicity of a path to one claim cannot increase the result.
    base["endpoints"][key] *= 2
    assert collect(base, facts) == r
    bundle = dict(
        seed=seed,
        size=size,
        case=case,
        query=s.query,
        slots=slots,
        actions=[facts[k] for k in slots],
        question=f"Does {key} supply independent support for {facts[key]}?",
        changed=key,
        dependencies={row[2][-1]: s.explain(row[2]) for row in r},
        manifest=model.info,
        compile_ms=compile_ms,
        checks=records,
    )
    Path("results/route.json").write_text(json.dumps(bundle, indent=2) + "\n")
    np.savez("results/route.npz", **model.w)
    print(key, r, compile_ms)


if __name__ == "__main__":
    # Choose a tied-source fixture with a genuine runner-up.
    build(3000, 0, 3)
