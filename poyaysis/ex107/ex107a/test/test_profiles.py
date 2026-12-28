import unittest
import numpy as np
from profiles import features, fit, scores, points, POOLS
from recognize import cosine


class Profiles(unittest.TestCase):
    def test_equivalence(self):
        z = np.random.default_rng(12).normal(size=(4, 20, 6))
        x = np.array([[1, 3, 4], [2, 8, 5]])
        y = np.array([[[1, 3], [3, 1]], [[2, 6], [6, 2]]])
        for name, f in features(z, x, y).items():
            for h in range(4):
                expected = cosine(z[h], x, y[:, 0], POOLS[name])
                np.testing.assert_allclose(f[:, 0, h], expected)
            np.testing.assert_allclose(f[:, 0], f[:, 1])

    def test_profiles(self):
        sample = np.random.default_rng(123).normal(size=(500, 2, 4)) * 0.08
        sample[:, 0] += 0.5
        f = np.array([[[0.5] * 4, [1.0] * 4, [0.0] * 4]])
        v = scores(f, fit(sample))
        for k in ("central", "joint", "guarded"):
            np.testing.assert_array_equal(points(v[k]), [[1.0, 1.0]])
        self.assertGreater(v["contrast"][0, 0], v["contrast"][0, 2])
        np.testing.assert_array_equal(points(v["average"]), [[0.0, 1.0]])

    def test_permutation_ties(self):
        f = np.random.default_rng(15).normal(size=(50, 2, 4))
        for v in scores(np.repeat(f[:, :1], 2, axis=1), fit(f)).values():
            np.testing.assert_allclose(points(v), 0.5)
