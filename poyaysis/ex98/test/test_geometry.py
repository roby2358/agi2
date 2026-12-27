import unittest
import numpy as np
import geometry as g


class Geometry(unittest.TestCase):
    def test_no_cross_poem_pairs(self):
        c = g.counts([np.array([9, 10, 11]), np.array([12, 13])], 2)
        self.assertEqual(c.sum(), 4)
        self.assertEqual(c[9, 11], 1)
        self.assertEqual(c[11, 12], 0)

    def test_orientation_and_tie(self):
        y = np.eye(2)
        self.assertEqual(g.assignment(y, y), 1)
        self.assertEqual(g.assignment(y[::-1], y), 0)
        self.assertEqual(g.assignment(np.ones_like(y), y), 0.5)

    def test_no_leaks(self):
        folds = list(g.folds(8))
        self.assertEqual(len(folds), 28)
        for held, orders in folds:
            self.assertFalse(np.isin(orders, held).any())
            self.assertEqual(len(set(orders[0])), 6)

    def test_parallel_displacements(self):
        np.testing.assert_allclose(g.shape(np.ones((4, 5))), [1, 1])

    def test_remove_generic_popularity(self):
        scores = np.eye(3) + np.array([0, 5, 0])
        np.testing.assert_array_equal(g.centered_ranks(scores), [1, 1, 1])

    def test_trio_is_held_out(self):
        x = np.vstack([np.eye(3), np.eye(3)])
        y = np.roll(x, 1, axis=1)
        result = g.trio(x, y, g.PAIRS)
        fit = result["other5"]
        np.testing.assert_allclose(fit["cosines"], np.eye(3))
        self.assertEqual(len(fit["assignments"]), 6)
        self.assertEqual(fit["assignments"]["water sand dirt"], 3)
        y[3:] = -y[3:]
        self.assertEqual(result["rotate_two"], g.trio(x, y, g.PAIRS)["rotate_two"])

    def test_word_cutoff_and_boundaries(self):
        from wordspace import tokenize
        from itertools import product

        terms = ["".join(t) for t in product("abcdefghijklm", repeat=3)]
        _, vocab, rows = tokenize([" ".join(terms), "aaa,\n  aaa!"])
        self.assertEqual(len(vocab), 2048)
        self.assertEqual(len(rows[0]), len(terms))
        self.assertEqual(rows[0][2048], 0)
        self.assertEqual(rows[0][-1], 0)
        self.assertEqual(rows[1].tolist(), [1, 1])
