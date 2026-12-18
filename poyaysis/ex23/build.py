"""Compile the change in a semantic operator into the existing attention output."""

import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ex17"))
from bank import Bank, kingdom, pack, fleet
from align import search, fit


def compile_update(base, goal):
    """Solve dO V = goal - O V using the minimum norm solution, then factor."""
    n = len(goal)
    V = base.w["V"][:, :, :n].reshape(-1, n)
    delta = goal - base.ov().sum(0)
    correction = delta @ np.linalg.pinv(V)
    if not np.allclose(correction @ V, delta, atol=1e-11, rtol=0):
        raise ValueError(
            "New map requires value directions absent from the frozen heads"
        )
    u, s, vh = np.linalg.svd(correction, full_matrices=False)
    rank = int(np.sum(s > 1e-11))
    if rank == 0:
        raise ValueError("No change to compile")
    a = np.sqrt(s[:rank, None]) * vh[:rank]
    b = np.zeros((base.info["d"], rank))
    b[n : 2 * n] = u[:, :rank] * np.sqrt(s[:rank])
    return a, b, s


def build():
    bank = Bank()
    bank.acquire("kingdom-pack", kingdom, pack)
    bank.acquire("pack-fleet", pack, fleet)
    bank.compose("kingdom-fleet", "kingdom-pack", "pack-fleet")
    grammar = json.loads((ROOT / "ex21/results.json").read_text())
    for k, prop in [("passive", "compiled"), ("followup", "context")]:
        perm = grammar[prop]["permutation"]
        slots = list(range(len(perm)))
        bank.install(k, np.eye(len(perm))[perm], slots, slots)
    # ex18 before and after resolving the rival, including the unused fifth row.
    left = kingdom + [("king", "appoints", "governor")]
    right = pack + [("wolf", "leads", "pack")]
    anchors = {"kingdom": "pack"}
    x = ["king", "kingdom", "governor", "province"]
    y = ["alpha", "wolf", "beta", "group", "pack"]
    assert len(search(left, right, anchors)) == 2

    def resolve(edges):
        (m,) = search(left, edges, anchors)
        f, info = fit(m, x, y, anchors)
        return f, info

    original, fields = resolve(pack)
    goal, _ = resolve(right + [("wolf", "appoints", "beta")])
    bank.install("leadership", original, fields["source"], fields["target"])
    bank.save("heads.npz")
    model = bank.entries["leadership"][0]
    a, b, s = compile_update(model, goal)
    # A nonzero column in padding cannot be created by changing O alone.
    try:
        compile_update(model, goal + np.eye(5)[-1:,].T @ np.eye(5)[-1:])
    except ValueError as exc:
        assert "directions" in str(exc)
    else:
        raise AssertionError("missing row-space guard")
    np.savez("wolf.npz", A=a, B=b)
    info = dict(
        target="leadership",
        projection="w_o",
        rank=len(a),
        alpha=len(a),
        singular_values=s.tolist(),
        base_sha256=hashlib.sha256(Path("heads.npz").read_bytes()).hexdigest(),
        adapter_sha256=hashlib.sha256(Path("wolf.npz").read_bytes()).hexdigest(),
    )
    Path("manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    Path("reference.json").write_text(
        json.dumps(dict(original=original.tolist(), goal=goal.tolist()), indent=2)
        + "\n"
    )
    print(info)


if __name__ == "__main__":
    build()
