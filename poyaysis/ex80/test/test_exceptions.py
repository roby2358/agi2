import unittest

import numpy as np

from exceptions import V, abstract, frequency, order, restore
from residuals import compile_rules, expand


class Exceptions(unittest.TestCase):
    def test_pair_counts(self):
        left, right, _, _ = frequency(np.array([[1, 2, 3]]))[0]
        self.assertEqual(left.sum(), 3)
        self.assertEqual(right.sum(), 6)
        self.assertEqual(left[3, 2], 1)
        self.assertEqual(left[2, 2], 0)
        self.assertEqual(right[2, 2], 1)

    def test_budget_and_replay(self):
        rng = np.random.default_rng(8120)
        truth = (rng.normal(size=(4, V, V)), rng.normal(size=(2, V, 128)))
        labels = np.arange(V) % 3
        base, size = abstract(truth, labels)
        self.assertEqual(size, (12, 3))
        rank = order(truth, base, (np.ones_like(truth[0]), np.ones(V)))
        for budget in [(0, 0), (128, 4), (V * V, V)]:
            program = compile_rules(labels, truth, base, rank, budget)
            result = expand(program)
            expected = restore(truth, base, rank, budget)
            for x, y in zip(result, expected):
                np.testing.assert_allclose(x, y, atol=1e-12)
        for x, y in zip(result, truth):
            np.testing.assert_allclose(x, y, atol=1e-12)
