import unittest
import json
import numpy as np
from solver import ROOT, load_space, solve, calibration, constraints, MODES
from evaluate_solver import repeated_pairs


class Solver(unittest.TestCase):
    def test_calibration(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=(4, 25, 5))
        calls = rng.integers(25, size=(80, 24))
        answers = rng.integers(25, size=(80, 12))
        profiles = calibration(z, calls, answers)
        self.assertEqual(len(profiles), 12)
        for j, p in enumerate(profiles):
            u = z[0, calls].mean(1)
            v = z[0, answers[:, : j + 1]].mean(1)
            expected = (
                (u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)
            ).mean()
            self.assertAlmostEqual(expected, p["real"][0])
            self.assertAlmostEqual(sum(p["weights"]), 1)
            lo, hi = p["upper"]
            _, penalty = constraints(np.array([[lo] * 4, [hi] * 4]), p)
            np.testing.assert_allclose(np.exp(penalty), [0.95, 0.5])

    def test_pair_counts(self):
        self.assertEqual(repeated_pairs([1, 2, 1], [2, 3, 2, 3]), 0.5)

    def test_replay(self):
        r = json.loads((ROOT / "results.json").read_text())
        terms, z, h = load_space()
        for example in r["examples"]:
            x = [terms.index(w) for w in example["call"].split()]
            for mode in MODES:
                y = solve(h, z, r["profiles"], x, example["seed"], mode)
                self.assertNotIn(0, y)
                self.assertEqual(" ".join(terms[i] for i in y), example[mode])
