import unittest
import numpy as np
from recognize import measure, join, summary
from heads import correspondence


class Recognition(unittest.TestCase):
    def test_order(self):
        h = np.random.default_rng(1).normal(size=(9, 9))
        x = np.array([[1, 2, 3, 4, 5]])
        y = np.array([[[6, 7, 8], [8, 7, 6]]])
        v = measure([h] * 4, x, y, list("abcdefghi"))
        for pool in (np.max, np.mean):
            np.testing.assert_allclose(
                v[pool.__name__ + "1"], correspondence([h], x[0], y[0, 0], pool)[0]
            )
        np.testing.assert_allclose(v["join1"][0], h[5, [6, 8]])
        self.assertEqual(summary(v["max1"])["rate"], [0.5])

    def test_equal_lags(self):
        h = np.arange(25).reshape(5, 5)
        actual = join(h, np.array([[1, 2]]), np.array([[3, 4]]), (1, 2))
        self.assertEqual(actual[0], (h[2, 3] + (h[1, 3] + h[2, 4]) / 2) / 2)
