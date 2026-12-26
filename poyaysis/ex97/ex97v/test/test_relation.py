import unittest
import numpy as np
from relation import fit, assess, NAMES, arranged, read


class TestRelation(unittest.TestCase):
    def test_independent_orders(self):
        for q, k, queries, records in arranged(NAMES[-2:], "combined"):
            np.testing.assert_allclose(
                read(queries, records, "after_the"),
                q @ np.array([[0.95, 0.05], [0.05, 0.95]]) @ k.T,
            )

    def test_trivial_map(self):
        row = assess([NAMES[-2:]], "plain", "uniform")
        self.assertEqual((row["max_error"], row["wins"]), (0, 0.5))

    def test_counterexample(self):
        self.assertEqual(fit()[1], "after_the")
        self.assertEqual(assess([NAMES[-2:]], "distractor", "after_the")["wins"], 0.5)
