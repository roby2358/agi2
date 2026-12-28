import unittest
import numpy as np
from run import tally, operators, adjustment, shift, novel, pair, top
from experiment import evidence, association, margins
from write import writes
from spaces import unseen


class Scale(unittest.TestCase):
    def setUp(self):
        self.rows = [
            np.array([1, 2, 3, 4, 1, 2, 3, 0, 1, 2, 4], np.int16),
            np.array([4, 2, 1, 2, 3, 2, 1, 4, 2, 1], np.int16),
        ]
        self.counts, self.edge, self.lag, self.keys = tally(self.rows, 5)
        self.held = np.ones((3, 2, 10), np.int16)
        self.held[:, :, 6:9] = [[1, 2, 3], [4, 2, 1]]
        self.held[1, 0, 6] = 0
        self.held[2, :, 6:9] = [[3, 3, 1], [2, 3, 3]]

    def test_pooled_change(self):
        rows = [s.astype(int) for s in self.rows]
        edge, views = evidence(rows, 5)
        ops = operators(self.counts, self.edge, self.lag, self.keys)
        np.testing.assert_array_equal(edge.toarray(), self.edge)
        for name, src in [
            ("association", association(rows, 5)),
            ("change", views["change"]),
        ]:
            x = src.toarray()
            np.testing.assert_allclose(ops[name], x / np.linalg.norm(x), atol=1e-12)

    def test_indexed_updates(self):
        e = np.eye(5)
        delta = writes(
            [s.astype(int) for s in self.rows], e, self.held[:, :, 6:8].astype(int)
        )
        expected = 2 * margins(delta, e[self.held[:, :, 8]])
        np.testing.assert_allclose(
            shift(e, self.held, adjustment(self.keys, self.edge, self.held)),
            expected,
            atol=1e-12,
        )
        np.testing.assert_array_equal(
            novel(self.keys, self.held, 5), unseen(self.rows, self.held)
        )

    def test_group_boundaries(self):
        rows = np.ones((9, 10), int)
        rows[:, 7] = [1, 2, 2, 2, 3, 3, 3, 3, 4]
        rows[:, 8] = np.arange(9)
        p = pair(rows)
        np.testing.assert_array_equal(p[:, :, 8], [[1, 2], [4, 5], [6, 7]])

    def test_gram(self):
        x = np.random.default_rng(105).normal(size=(12, 24))
        u, s = top(x @ x.T, 5)
        ref, vals, _ = np.linalg.svd(x, full_matrices=False)
        np.testing.assert_allclose(u @ u.T, ref[:, :5] @ ref[:, :5].T, atol=1e-12)
        np.testing.assert_allclose(s, vals[:5])
