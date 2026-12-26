import unittest
import numpy as np
from scipy.special import rel_entr
from discovery import aggregate, merge, events, arrays, loss, predict
from checks import fixed, equal_cue


class Discovery(unittest.TestCase):
    def test_lines(self):
        rows = list(events(["hear the birds\nsee the moon"]))
        self.assertEqual(
            rows, [(0, "hear", "the", "birds", 2), (0, "see", "the", "moon", 2)]
        )
        counts, data = arrays(rows, [(0, "hear", "a", "bell", 2)], ["hear", "see"], 3)
        self.assertEqual(data[0, 2], counts.shape[1] - 1)
        self.assertTrue(np.isfinite(predict(counts, np.arange(2), data)).all())

    def test_optimal_identical_rows(self):
        x = np.array([[3.0, 1], [1, 3], [6, 2], [2, 6]])
        ids = merge(x, 2)
        self.assertEqual(ids[0], ids[2])
        self.assertNotEqual(ids[0], ids[1])
        self.assertAlmostEqual(loss(x, ids), 0)
        self.assertGreater(loss(x, np.zeros(4, int)), 0)

    def test_kl_identity(self):
        x = np.array([[4.0, 0, 3], [1, 7, 0], [1, 2, 3]])
        ids = np.array([0, 0, 1])
        reference = equal_cue(x)
        compressed = equal_cue(aggregate(x, ids))[ids]
        empirical = np.average(rel_entr(reference, compressed).sum(1), weights=x.sum(1))
        self.assertAlmostEqual(loss(x, ids), empirical / np.log(2))

    def test_unseen_backoff(self):
        x = np.array([[1.0, 0, 0], [0, 9, 0]])
        data = np.array([[0, 0, 2, 1], [1, 1, 2, 2]])
        np.testing.assert_allclose(
            fixed(x, np.arange(2), data), fixed(x, np.zeros(2, int), data)
        )
