import unittest
import numpy as np
from experiment import trial
from intertwining import constraint, gram, mapped
from evaluation import score


class Tests(unittest.TestCase):
    def test_direct(self):
        rng = np.random.default_rng(88)
        x, y = rng.normal(size=(2, 4, 3, 3))
        a, b = rng.normal(size=(2, 2, 3))
        c = np.vstack([constraint(i, j) for i, j in zip(x, y)])
        np.testing.assert_allclose(gram(x, y), c.T @ c, atol=1e-12)
        design = np.vstack([np.kron(a, np.eye(3)), c, np.sqrt(1e-5) * np.eye(9)])
        rhs = np.r_[b.ravel(), np.zeros(len(c) + 9)]
        np.testing.assert_allclose(
            mapped(a, b, gram(x, y)).ravel("F"),
            np.linalg.lstsq(design, rhs, rcond=None)[0],
        )

    def test_ties(self):
        np.testing.assert_allclose(
            score(np.zeros((1, 2)), np.ones((4, 2)), [2]), [0.25, 0.75, 25 / 48]
        )

    def test_sweep(self):
        rows, dofs = trial(0)
        self.assertEqual(len(rows), 700)
        self.assertEqual(len(dofs), 4)
        self.assertTrue(all(np.all(np.diff(d[2:]) <= 0) for d in dofs))
        self.assertGreater(next(r[6] for r in rows if r[1:5] == [0, 8, 3, "D"]), 0.95)
