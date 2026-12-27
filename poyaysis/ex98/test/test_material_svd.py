import unittest
import numpy as np
from material_svd import inverse, coefficients


class Material(unittest.TestCase):
    def test_fit_and_holdout(self):
        x, y = np.random.default_rng(98).normal(size=(2, 8, 64))
        np.testing.assert_allclose(x @ inverse(x, 8) @ y, y, atol=1e-12)
        c = coefficients(x, 7)
        np.testing.assert_array_equal(np.diag(c), np.zeros(8))
        for i in range(8):
            mask = np.arange(8) != i
            expected = x[i] @ np.linalg.pinv(x[mask]) @ y[mask]
            np.testing.assert_allclose(c[i] @ y, expected, atol=1e-12)
