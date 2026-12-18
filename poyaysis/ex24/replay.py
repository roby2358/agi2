"""Replay in a new process with NumPy and the ex14 forward pass only."""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex14"))
from compiler import Frozen


def main():
    meta = json.loads((HERE / "results/route.json").read_text())
    with np.load(HERE / "results/route.npz", allow_pickle=False) as data:
        model = Frozen(dict(data), meta["manifest"], [])

    def apply(x, address=0):
        payload = np.array([[x, np.zeros(len(x))]])
        return model.forward(payload, np.array([[0, 1]]), np.array([address]))[0][0]

    answers = []
    for case in meta["checks"]:
        out = apply(case["input"])
        np.testing.assert_allclose(out, case["expected"], atol=1e-8)
        assert abs(apply(case["input"], 1)).max() < 1e-8
        winner = meta["actions"][int(out.argmax())]
        answers.append(winner)
        print(case["event"], winner, out.round(3))
    assert answers[0] == answers[-1] != answers[1]
    timings = []
    for _ in range(500):
        start = time.perf_counter_ns()
        apply(meta["checks"][0]["input"])
        timings.append((time.perf_counter_ns() - start) / 1e6)
    print("median ms", statistics.median(timings))
    assert "landscape" not in sys.modules and "scipy" not in sys.modules


if __name__ == "__main__":
    main()


def bag_demo():
    meta = json.loads((HERE / "results/bags.json").read_text())
    with np.load(HERE / "results/bags.npz", allow_pickle=False) as arrays:
        model = Frozen(dict(arrays), meta["manifest"], [])

    def lookup(pairs, wanted):
        matches = [i for i, (name, color) in enumerate(pairs) if name == wanted]
        if len(matches) != 1:
            return None
        vocab = sorted(set(c for _, c in pairs))
        payload = np.eye(2)[[vocab.index(c) for _, c in pairs]]
        out = model.forward(payload[None], np.array([[0, 1]]), np.array(matches))[0]
        return vocab[int(out.argmax())]

    checks = meta["checks"] + [
        [[["moons", "ochre"], ["kites", "indigo"]], "moons", "ochre"]
    ]
    for pairs, wanted, expected in checks:
        assert lookup(pairs, wanted) == lookup(pairs[::-1], wanted) == expected
    assert lookup([["moons", "red"], ["moons", "blue"]], "moons") is None
    print("Bag tests passed in both orders:", len(checks))


if __name__ == "__main__":
    bag_demo()
