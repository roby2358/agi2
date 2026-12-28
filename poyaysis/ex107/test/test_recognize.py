import unittest
import numpy as np
from recognize import measure, join, summary, operators, cosine
from heads import scores


class Recognition(unittest.TestCase):
    def test_factorization(self):
        rng = np.random.default_rng(107)
        e = rng.normal(size=(9, 5))
        w = rng.normal(size=(5, 8 * 3))
        for t, h in zip(operators(w), scores(e, w), strict=True):
            np.testing.assert_allclose(e @ t @ e.T, h, atol=1e-12)

    def test_zero_mean(self):
        z = np.array([[1.0, -1.0], [-1.0, 1.0]])
        self.assertEqual(
            cosine(z, np.array([[0, 1]]), np.array([[1, 1]]), np.mean)[0], 0
        )

    def test_order(self):
        rng = np.random.default_rng(1)
        e = rng.normal(size=(9, 5))
        ts = rng.normal(size=(4, 5, 5))
        x = np.array([[1, 2, 3, 4, 5]])
        y = np.array([[[6, 7, 8], [8, 7, 6]]])
        v = measure(e, ts, x, y, list("abcdefghi"))
        for i, t in enumerate(ts, 1):
            for pool in (np.max, np.mean):
                a = pool(e[x[0]] @ t, axis=0)
                b = pool(e[y[0, 0]] @ t, axis=0)
                expected = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
                np.testing.assert_allclose(v[f"{pool.__name__}{i}"], expected)
        np.testing.assert_allclose(v["join1"][0], e[5] @ ts[0] @ e[[6, 8]].T)
        self.assertEqual(summary(v["max1"])["rate"], [0.5])

    def test_equal_lags(self):
        h = np.arange(25).reshape(5, 5)
        actual = join(h, np.array([[1, 2]]), np.array([[3, 4]]), (1, 2))
        self.assertEqual(actual[0], (h[2, 3] + (h[1, 3] + h[2, 4]) / 2) / 2)
