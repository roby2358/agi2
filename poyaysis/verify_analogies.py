"""Run with the same environment as the experiments."""

import csv
import unittest
from pathlib import Path

import numpy as np

from ex09.experiment import trial
from ex10.world import boundary, learn, propose, train, world

ROOT = Path(__file__).resolve().parent


class Analogies(unittest.TestCase):
    def test_swap(self):
        for external in (False, True):
            good, total, global_error, local, *_ = trial(4, 0, False, external)
            self.assertEqual(good, total)
            self.assertEqual(local, 0)
            self.assertEqual(global_error > 0, external)

    def test_sparse(self):
        _, donors, seen, truth, *_ = world(0)
        rules = learn(donors)
        for r, t in zip(seen, truth, strict=True):
            self.assertLessEqual(r, t)
            p = propose(r, rules)
            self.assertFalse(r & p.keys())
            for x in p:
                if " " in x:
                    self.assertLessEqual(set(x.split()[::2]), r | p.keys())

    def test_context(self):
        examples = [{"a", "b", "c"} for _ in range(40)] + [
            {"a", "b", "except"} for _ in range(10)
        ]
        rules = learn(examples)
        r = {"a", "b", "except"}
        self.assertIn("c", propose(r, rules))
        self.assertNotIn("c", propose(r, rules, boundary(examples)))

    def test_laplacian(self):
        # Full rank and one aligned pair give the exact smoothed target.
        _, y, _ = train([{"signals", "monitors"}], [{"signals"}], [set()], True)
        np.testing.assert_allclose(y, [[1 / 3, 1]])

    def test_saturation(self):
        with (ROOT / "ex11/results.csv").open() as f:
            last = {(r["seed"], r["mode"]): r for r in csv.DictReader(f)}
        self.assertEqual(len(last), 20)
        self.assertTrue(all(r["new"] == "0" for r in last.values()))


if __name__ == "__main__":
    unittest.main()
