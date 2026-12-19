"""Find the minimum-rank orthogonal self-intertwiner fixing the all-ones vector."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ex08.domains import N, REL, ROLES, world

TOL = 1e-9
VISITS = REL.index("visits")
CORE = [r for r in range(len(REL)) if r != VISITS]


def kingdom(seed):
    rng = np.random.default_rng(seed)
    edges = world(rng)
    ids = rng.permutation(N)
    ops = np.zeros((len(REL), N, N))
    for src, verb, dst in edges:
        ops[verb, ids[dst], ids[src]] = 1
    names = np.array([ROLES[i][0].lower() for i in np.argsort(ids)])
    return ops, names


def swap_destinations(ops, names):
    """Preserve all typed degrees but exchange one city's and the palace's parents."""
    modified = ops.copy()
    contains = modified[REL.index("contains")]
    index = list(names).index
    rows = [index("city 1"), index("palace")]
    cols = [index("province 1"), index("kingdom")]
    contains[np.ix_(rows, cols)] = [[0, 1], [1, 0]]
    for axis in (1, 2):
        assert np.array_equal(modified.sum(axis=axis), ops.sum(axis=axis))
    return modified


def discover(ops):
    """Close the constant vector under all actions and their transposes."""
    size = ops.shape[-1]
    q = np.ones((size, 1)) / np.sqrt(size)
    ranks = [1]
    while q.shape[1] < size:
        columns = np.column_stack([q, *(ops @ q), *(ops.transpose(0, 2, 1) @ q)])
        u, sigma, _ = np.linalg.svd(columns, full_matrices=False)
        rank = int((sigma > TOL).sum())
        if rank == q.shape[1]:
            break
        q = u[:, :rank]
        ranks.append(rank)
    return q @ q.T, ranks


def classes(f):
    """Read equal columns after solving, never as input to the solver."""
    return np.unique(f.round(8), axis=1, return_inverse=True)[1].ravel()


def errors(f, ops):
    return np.linalg.norm(f @ ops - ops @ f, axis=(1, 2))


def role(name):
    return name.rstrip(" 0123456789")


def check(f, ops):
    return max(
        np.linalg.norm(f @ f - f),
        np.linalg.norm(f - f.T),
        np.linalg.norm(f.sum(axis=1) - 1),
        errors(f, ops).max(),
    )


def transfer(f, action, reference):
    """Reveal one outgoing column per repeated source class. Score the other sources."""
    groups = classes(f)
    right = total = 0
    for group in np.unique(groups):
        sources = np.flatnonzero(groups == group)
        if len(sources) < 2:
            continue
        demo = sources[0]
        if not action[:, demo].any():
            continue
        prediction = f @ action[:, demo]
        for source in sources[1:]:
            total += 1
            if np.linalg.norm(prediction - reference @ action[:, source]) < TOL:
                right += 1
    return right, total


def trial(seed):
    ops, names = kingdom(seed)
    truth = np.array([role(name) for name in names])
    same = truth[:, None] == truth[None, :]
    reference = same / same.sum(axis=0)
    f, ranks = discover(ops[CORE])
    full, full_ranks = discover(ops)
    core_error = check(f, ops[CORE])
    full_error = check(full, ops)
    assert max(core_error, full_error) < TOL
    assert np.max(abs(f - reference)) < TOL

    # Factor the in-world projection as F = L C, using the discovered classes.
    ids = classes(f)
    c = np.eye(len(np.unique(ids)))[ids].T
    lift = c.T / c.sum(axis=1)
    abstract = c @ ops[CORE] @ lift
    assert np.max(abs(f - lift @ c)) < TOL
    assert np.max(abs(c @ ops[CORE] - abstract @ c)) < TOL

    probes = {}
    for held in CORE:
        visible = ops[[r for r in CORE if r != held]]
        blind, history = discover(visible)
        assert check(blind, visible) < TOL
        right, total = transfer(blind, ops[held], reference)
        probes[REL[held]] = dict(
            rank=history[-1],
            right=right,
            queries=total,
            commutes=bool(errors(blind, ops[[held]])[0] < TOL),
        )
    changed = swap_destinations(ops, names)[CORE]
    repaired, swap_ranks = discover(changed)
    assert check(repaired, changed) < TOL
    affected = np.char.endswith(names, " 1")
    assert np.allclose(repaired[:, affected], np.eye(N)[:, affected])
    assert swap_ranks[-1] == 16
    shuffled = np.random.default_rng(1000 + seed).permutation(N)
    wrong = f[shuffled][:, shuffled]
    return dict(
        ranks=ranks,
        full_ranks=full_ranks,
        swap_ranks=swap_ranks,
        swap_error=float(np.linalg.norm(errors(f, changed))),
        error=core_error,
        full_error=full_error,
        visits_error=errors(f, ops)[VISITS],
        shuffled_error=float(np.linalg.norm(errors(wrong, ops[CORE]))),
        probes=probes,
    )


def run():
    rows = [trial(i) for i in range(100)]
    summary = {}
    for key in ("ranks", "full_ranks", "swap_ranks"):
        summary[key] = dict(Counter(" → ".join(map(str, row[key])) for row in rows))
    for key in ("error", "full_error", "visits_error", "shuffled_error", "swap_error"):
        values = [row[key] for row in rows]
        summary[key] = dict(
            min=min(values), mean=float(np.mean(values)), max=max(values)
        )
    summary["probes"] = {}
    for verb in rows[0]["probes"]:
        probes = [row["probes"][verb] for row in rows]
        summary["probes"][verb] = dict(
            ranks=dict(Counter(str(p["rank"]) for p in probes)),
            commutes=sum(p["commutes"] for p in probes),
            right=sum(p["right"] for p in probes),
            queries=sum(p["queries"] for p in probes),
        )
    return summary


if __name__ == "__main__":
    report = json.dumps(run(), indent=2, ensure_ascii=False)
    print(report)
    (HERE / "results.json").write_text(report + "\n")
