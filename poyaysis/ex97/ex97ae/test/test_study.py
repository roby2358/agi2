import unittest
import numpy as np
from scipy.special import softmax
from study import visible_matches, channels, combine, features, compile_tables


class Pointer(unittest.TestCase):
    def test_causal(self):
        ids = np.array([0, 8, 9, 10, 7, 8, 9, 10, 11])
        v, s, g = features(ids, np.arange(len(ids)))
        self.assertEqual(s[7, 4] // 12, 3)
        self.assertFalse(v[:, 0].any())
        for i in range(len(ids)):
            valid, source, gate = features(ids[: i + 1], np.array([i]))
            np.testing.assert_array_equal(v[i, : i + 1], valid[0])
            np.testing.assert_array_equal(s[i, : i + 1], source[0])
            self.assertEqual(g[i], gate[0])

    def test_future_occurrence_is_new(self):
        ids = np.array([0, 9, 10, 9])
        seen = visible_matches(ids, np.arange(3), ids[1:])
        np.testing.assert_array_equal(seen.any(1), [False, False, True])

    def test_joint(self):
        ids = np.array([0, 1, 2, 1])
        v = np.array([[-np.inf, 2.0, 3.0]])
        c = np.array([[-np.inf, 1.0, 5.0, 2.0]])
        tables = compile_tables([ids])
        arms = channels(ids, np.array([3]), v, c, tables)
        joint = softmax(np.r_[v[0], c[0]])
        expected = joint[:3] + np.bincount(ids, joint[3:], minlength=3)
        seen = {}
        for name, p, mass in combine(
            softmax(v[0]), arms, lambda w: np.bincount(ids, w[0])
        ):
            self.assertAlmostEqual(p.sum(), 1)
            if name == "baseline":
                np.testing.assert_allclose(p, expected)
            seen[name] = mass[0]
        self.assertEqual(seen["source"], seen["baseline"])
        self.assertEqual(seen["mass"], seen["treatment"])

    def test_no_legal_sources(self):
        ids = np.array([0, 3, 3])
        for m, p in channels(
            ids,
            np.array([2]),
            np.ones((1, 3)),
            np.full((1, 3), -np.inf),
            (np.ones(32), np.zeros(48)),
        ):
            self.assertEqual(m[0], 0)
            self.assertEqual(p.sum(), 0)
