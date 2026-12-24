import unittest

import numpy as np

from mapped import mapped
from refine import trace


class TableTests(unittest.TestCase):
    def test_exact(self):
        ids = np.load("build/select.npz")["ids"][:4]
        plain = trace(ids, [256, 1, 1])
        for result in [
            mapped(ids, np.tile(np.arange(384), (4, 1)), [3] * 4),
            mapped(ids, np.zeros((4, 384)), [0] * 4),
        ]:
            for a, b in zip(plain, result):
                np.testing.assert_array_equal(a, b)

    def test_causal(self):
        ids = np.load("build/select.npz")["ids"][:4]
        altered = ids.copy()
        altered[:, 32:] = 0
        labels = np.tile(np.arange(384) % 64, (4, 1))
        for mode in (1, 2, 3):
            p, q = [
                mapped(x, labels, [mode] * 4)[2].reshape(4, 64, 384)
                for x in (ids, altered)
            ]
            np.testing.assert_array_equal(p[:, :32], q[:, :32])
            self.assertFalse(
                np.array_equal(p, trace(ids, [256, 1, 1])[2].reshape(p.shape))
            )
