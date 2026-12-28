import unittest
import numpy as np
from views import geometry, relation, tally, logits, mixed, role_pairs


class Views(unittest.TestCase):
    def test_preserve(self):
        e, q, k, b = [
            np.random.default_rng(i).normal(size=s)
            for i, s in enumerate([(40, 4), (4, 4), (4, 4), (4, 4)])
        ]
        r = geometry(e, b)
        np.testing.assert_allclose(
            logits(e, q, k),
            logits(e @ r, np.linalg.solve(r, q), np.linalg.solve(r, k)),
            atol=1e-10,
        )

    def test_reverse(self):
        rows = [np.array([1, 2, 1, 3]), np.array([4, 1, 2])]
        c = tally(rows, 5)
        self.assertEqual(c[3, 4], 0)
        np.testing.assert_array_equal(tally([x[::-1] for x in rows], 5), c.T)
        np.testing.assert_allclose(relation(c.T, np.eye(5)), relation(c, np.eye(5)).T)

    def test_roles(self):
        edges = np.array([[i, 2 * i + 10 + j] for i in range(6) for j in range(2)])
        a, b, c = role_pairs(edges)
        np.testing.assert_array_equal(a // 2, b // 2)
        self.assertTrue(np.all(a // 2 != c // 2))

    def test_order(self):
        x = np.zeros((40, 40))
        y = np.eye(40, k=5) * 1000
        self.assertEqual(mixed(x, y, [1, 2], 106)[0], 7)
        self.assertEqual(mixed(x, y, [2, 1], 106)[0], 6)
