import unittest

import numpy as np

from intertwine import FIT, TEST, action, discrete, gain


class OutputActions(unittest.TestCase):
    def test_no_held_out_targets(self):
        rng = np.random.default_rng(80)
        y = rng.normal(size=(FIT + TEST, 8))
        delta = rng.normal(size=y.shape)
        for fn in (action, discrete):
            expected = fn(y, delta)
            actual = fn(y, delta[:FIT])
            np.testing.assert_array_equal(actual, expected)

    def test_discrete_swap(self):
        y = np.tile([[-1.0, 0.0], [1.0, 0.0]], ((FIT + TEST) // 2, 1))
        delta = -2 * y
        pred = discrete(y, delta)
        self.assertEqual(gain(delta[FIT:], pred), 1)
        self.assertEqual(gain(delta[FIT:], 0), 0)
