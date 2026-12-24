import unittest
import numpy as np
from run import distances, replacement_error, representatives


class Distances(unittest.TestCase):
    def test_against_enumeration(self):
        rng = np.random.default_rng(78)
        left, right = rng.normal(size=(2, 7, 7))
        left = np.pad(left, ((0, 0), (0, 1)))
        s = left[:, :, None] + right[:, None, :]
        d = distances((left, right))
        for i in range(7):
            for j in range(7):
                expected = max(abs(s.take(i, k) - s.take(j, k)).max() for k in range(3))
                self.assertAlmostEqual(d[i, j], expected)
        rep = representatives(d, np.array([0, 0, 0, 1, 1, 2, 2]))
        self.assertTrue(np.array_equal(rep[rep], rep))
        replaced = s[np.ix_(rep, np.r_[rep, 7], rep)]
        self.assertAlmostEqual(
            np.abs(s - replaced).max(), replacement_error((left, right), rep)
        )
