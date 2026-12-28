import unittest
import numpy as np
from scipy.special import softmax
from semantic import compile_head, logits
from sweep import basis, shared, credit


class Sweep(unittest.TestCase):
    def test_original(self):
        m = np.random.default_rng(1).normal(size=(24, 24))
        m -= m.mean(1, keepdims=True)
        u, s = basis(m, 8)
        np.testing.assert_allclose(
            shared(m, u, s), logits(*compile_head(softmax(m, axis=1), 8)), atol=1e-10
        )

    def test_tie(self):
        self.assertEqual(credit(np.zeros((4, 4)), np.array([[0, 1, 2, 3]]))[0], 0.5)
