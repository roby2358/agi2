import unittest
import numpy as np
from preserve import operators, exchange, frame, unit


class Preservation(unittest.TestCase):
    def test_extensions(self):
        x, y = unit(np.random.default_rng(98).normal(size=(2, 2, 12)))
        ops = operators(x, y)
        for name, f in ops.items():
            np.testing.assert_allclose(f @ exchange(x), exchange(y) @ f, atol=1e-12)
            if name != "orthogonal":
                np.testing.assert_allclose(x @ f.T, y, atol=1e-12)
        q = ops["orthogonal"]
        np.testing.assert_allclose(q.T @ q, np.eye(12), atol=1e-12)
        p = np.eye(12) - frame(x) @ frame(x).T
        h = ops["exact_complement"] @ p
        np.testing.assert_allclose(h.T @ h, p, atol=1e-12)
        np.testing.assert_allclose(y @ h, 0, atol=1e-12)
        self.assertLessEqual(
            np.linalg.norm(ops["closest_identity"] - np.eye(12)),
            np.linalg.norm(ops["exact_complement"] - np.eye(12)),
        )

    def test_identity_pair(self):
        x = np.eye(6)[:2]
        for name, f in operators(x, x).items():
            if name != "minimum":
                np.testing.assert_allclose(f, np.eye(6), atol=1e-12)
