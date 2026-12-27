import unittest

import numpy as np
from scipy import sparse

from corpus import V
from model import bridge_votes
from study import sparse_model


class TestSparseBridge(unittest.TestCase):
    def setUp(self):
        self.keys = np.array([V * 6 + 7, V * 6 + 8])
        self.counts = sparse.csr_matrix(
            ([2, 1, 1], ([0, 0, 1], [9, 10, 11])), shape=(2, V)
        )
        self.base = dict(
            bridge_ptr=np.searchsorted(self.keys, np.arange(V + 1) * V),
            bridge_right=self.keys % V,
            bridge_prior=np.log([3, 1]),
            advance=np.zeros((V, 2)),
            topics=np.zeros((V, 2)),
        )

    def test_sparse_pool(self):
        model = sparse_model(self.base, self.keys, self.counts)
        model["advance"][7, 0] = np.log(2)
        ids = np.array([[6, 7, 6]])
        trace = np.array([[[0, 0], [0, 0], [1, 0]]])
        attention = np.zeros((1, 3, 3))
        actual = bridge_votes(ids, attention, trace, model)
        expected = np.zeros_like(actual)
        expected[0, 0, 9:12] = np.array([2, 1, 1]) / 4
        expected[0, 2, 9:12] = np.array([4, 2, 1]) / 7
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        last = bridge_votes(ids, attention, trace, model, last=True)
        np.testing.assert_allclose(last, expected[:, -1:], atol=1e-7)

    def test_reject_misaligned_histograms(self):
        with self.assertRaises(AssertionError):
            sparse_model(self.base, self.keys, self.counts[::-1])
