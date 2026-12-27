import unittest
import numpy as np
from relations import features, predict, assignment_credit, swaps


class Relations(unittest.TestCase):
    def test_withholding(self):
        rng = np.random.default_rng(98)
        groups = np.repeat(np.arange(4), 3)
        x = rng.normal(size=(12, 5))
        y = rng.normal(size=(12, 5))
        original = predict(x, y, groups)
        y[:3] *= -1
        np.testing.assert_allclose(original[:3], predict(x, y, groups)[:3])

    def test_separate_maps(self):
        x = np.repeat(np.eye(3), 3, axis=0)
        r = np.tile(np.eye(3), (3, 1))
        z = features(x, r)["tensor"]
        np.testing.assert_allclose(z @ z.T, np.eye(9))
        for row in swaps(r, np.eye(9), np.arange(9)).values():
            self.assertEqual(row["tie"], 3)

    def test_ties(self):
        self.assertEqual(assignment_credit(np.eye(3)), 1)
        self.assertAlmostEqual(assignment_credit(np.ones((3, 3))), 1 / 6)
