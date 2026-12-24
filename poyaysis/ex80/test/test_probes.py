import unittest

import numpy as np

from pooling import adjust, keys
from probes import Daughter, clusters, forward, torch
from transfer import matched


class ProbeTests(unittest.TestCase):
    def test_patch(self):
        m = Daughter.load("../ex76")
        ids = torch.tensor(np.load("build/fit.npz")["ids"][:3, :16])
        p, updates, _ = forward(m, ids, {})
        torch.testing.assert_close(p, m.forward(ids)[:, -1].exp())
        for i, u in enumerate(updates):
            torch.testing.assert_close(p, forward(m, ids, {i: u})[0])

    def test_groups(self):
        x = np.array([0.0, 8.0, 1.0, 9.0])
        labels = clusters(abs(x[:, None] - x), 2)
        np.testing.assert_array_equal(labels, [0, 1, 0, 1])
        a, b, c = matched(labels, np.random.default_rng(8))
        np.testing.assert_array_equal(labels[a], labels[b])
        np.testing.assert_array_equal(np.sort(b), np.sort(c))
        self.assertTrue(((a != b) & (a != c)).all())

    def test_boundaries(self):
        ids = np.arange(128)
        labels = np.arange(384)
        codes = keys(ids, 7, labels)
        self.assertEqual(codes[64] % 385, 384)
        self.assertEqual(codes[71] % 385, 64)
        p = adjust(np.array([[0.5, 0.5]]), np.array([[1.0, -1.0]]), 1.0)
        np.testing.assert_array_equal(p, [[1.0, 0.0]])
