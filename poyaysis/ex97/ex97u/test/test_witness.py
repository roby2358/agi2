import unittest
import numpy as np
from witness import factor, compile_head, attention, NAMES
from scipy.special import softmax


class Witness(unittest.TestCase):
    def test_inverse(self):
        p = np.array([[0.95, 0.05], [0.05, 0.95]])
        q, k = factor(p)
        self.assertEqual(q.shape[1], 1)
        np.testing.assert_allclose(softmax(q @ k.T, axis=1), p)
        with self.assertRaises(ValueError):
            factor(np.eye(2))

    def test_order(self):
        h = compile_head()
        for a, b in zip(NAMES, NAMES[1:]):
            np.testing.assert_allclose(
                attention(h, [a, b], [b, a]), [[0.05, 0.95], [0.95, 0.05]]
            )
        np.testing.assert_allclose(
            attention(h, ["mother"], ["mother", "mother"]), [[0.5, 0.5]]
        )
