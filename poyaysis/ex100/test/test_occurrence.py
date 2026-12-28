import unittest
import numpy as np
from occurrence import successors, windows, update, donors, make_updates


class OccurrenceTest(unittest.TestCase):
    def setUp(self):
        self.emb = np.eye(9)
        self.emb[0] = 0
        self.seqs = [np.array([1, 2, 3]), np.array([4, 2, 5])]

    def test_conditional_residual(self):
        e = self.emb
        prior = successors(windows(self.seqs, 2), e)
        actual = update(
            self.seqs, e, prior, np.array([[1, 2], [4, 2], [0, 2], [3, 2]]), 1
        )
        d = (e[3] - e[5]) / 18
        np.testing.assert_allclose(actual, [d, -d, e[0], e[0]])

    def test_lag_two_keeps_target_fixed(self):
        seqs = [np.array([8, 8, 8, 8, 8, a, 6, 2, b]) for a, b in [(1, 3), (4, 5)]]
        prefix = np.array([s[:8] for s in seqs])
        result = make_updates(seqs, self.emb, prefix)
        np.testing.assert_allclose(result["previous"], 0)
        d = (self.emb[3] - self.emb[5]) / 126
        np.testing.assert_allclose(result["seven"], [d, -d])

    def test_donor_ending(self):
        seqs = [np.arange(9), np.arange(8, -1, -1)]
        prefix = windows(seqs, 8)[::-1]
        sample = donors(seqs, prefix)
        np.testing.assert_array_equal(sample[:, -1], prefix[:, -1])
        np.testing.assert_array_equal(sample, donors(seqs, prefix))
