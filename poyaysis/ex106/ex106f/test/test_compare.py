import unittest
import numpy as np
from compare import axes, predict
from heads import shared, scores


class Comparison(unittest.TestCase):
    def test_joint(self):
        m = np.random.default_rng(2).normal(size=(50, 32))
        u = axes(m, 12)
        for block, expected in zip(
            np.split(m, 4, axis=1), scores(*shared(m, 12)), strict=True
        ):
            np.testing.assert_allclose(predict(block, u), expected, atol=1e-10)

    def test_unrestricted(self):
        m = np.random.default_rng(2).normal(size=(50, 8))
        np.testing.assert_allclose(predict(m, axes(m, 8)), predict(m, None), atol=1e-10)
