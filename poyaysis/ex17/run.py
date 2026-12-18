import json, time
import numpy as np
from bank import Bank, kingdom, pack, fleet, compile_maps
from language import question


def main():
    b = Bank()
    start = time.perf_counter()
    b.acquire("kp", kingdom, pack)
    b.acquire("pf", pack, fleet)
    print("acquire ms", 1000 * (time.perf_counter() - start))
    b.enabled = False
    questions = [
        "Who in a pack is like a king?",
        "What is the pack equivalent of a king?",
    ]
    log = []
    for text in questions:
        op, role, target = question(text)
        assert op == "map" and target == "pack"
        answer = b.query("kp", role)
        assert answer == "alpha"
        log.append([text, answer, b.searches])
    b.compose("kf", "kp", "pf")
    assert b.searches == 2
    import tempfile

    with tempfile.TemporaryDirectory() as root:
        path = root + "/bank.npz"
        b.save(path)
        restored = Bank.load(path)
        assert restored.query("kf", "king") == "admiral" and restored.searches == 0
    ref = Bank()
    ref.acquire("direct", kingdom, fleet)
    answers = {
        x: [b.query("kf", x), ref.query("direct", x)] for x in b.entries["kf"][1]
    }
    assert all(a == d for a, d in answers.values()) and answers["king"][0] == "admiral"
    ops = [m.ov().sum(0) for m, _, _ in b.entries.values()]
    error = float(np.linalg.norm(ops[-1] - ref.entries["direct"][0].ov().sum(0)))
    # Consolidate identical role orderings, retain a separate vocabulary per route.
    shared = compile_maps(ops, [], np.eye(4), np.eye(4), width=2, addresses=1)
    identical = []
    for i, (k, (_, x, y)) in enumerate(b.entries.items()):
        batch = np.eye(4)[:, None, :]
        out = shared.forward(
            batch, np.zeros((4, 1), int), np.zeros(4, int), group=i, hard=True
        )[0]
        assert np.allclose(out.T, ops[i])
        identical.append(np.array_equal(out.argmax(1), ops[0].argmax(0)))
    # Force a common map and count interference on the same inputs.
    hits = [int(sum(f.argmax(0) == ops[0].argmax(0))) for f in ops]
    bad = np.roll(ops[0], 1, axis=0)
    b.install("corrupt", bad, *b.entries["kp"][1:])
    assert all(b.query("corrupt", x) != b.query("kp", x) for x in b.entries["kp"][1])
    params = [m.info["parameters"] for m, _, _ in list(b.entries.values())[:3]]
    result = dict(
        searches=b.searches,
        questions=log,
        composition=answers,
        error=error,
        matrices=[f.tolist() for f in ops],
        parameters=params,
        grouped=shared.info,
        forced_sharing_hits=hits,
    )
    print(error, params, shared.info["parameters"], hits)
    open("results.json", "w").write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
