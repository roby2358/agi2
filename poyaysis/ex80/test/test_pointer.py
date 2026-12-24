import unittest

import numpy as np

from pointer import Daughter, V, combine, features, hidden, torch


class PointerTests(unittest.TestCase):
    def test_joint_distribution_adds_repeated_characters(self):
        ids = torch.tensor([[1, 2, 1]])
        logits = torch.zeros(1, 3, V)
        scores = torch.zeros(1, 3, 3).masked_fill(
            torch.ones(3, 3).triu(1).bool(), -torch.inf
        )
        p, copy = combine(ids, logits, scores)
        self.assertAlmostEqual(p[0, 2, 1].item(), 3 / (V + 3))
        self.assertAlmostEqual(p[0, 2, 2].item(), 2 / (V + 3))
        self.assertEqual(copy[0, 0, 1:].sum().item(), 0)
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, :, 0]))

    def test_successor_vote_and_causality(self):
        ids = np.array([[2, 3, 4, 2, 3, 7]])
        labels = np.arange(V) % 41
        f = features(ids, labels)
        before = features(ids[:, :5], labels)
        for k in f:
            np.testing.assert_array_equal(f[k][:, :15], before[k])
        np.testing.assert_array_equal(before["literal"][0, -5:], [0, 0, 1, 0, 0])
        self.assertEqual(before["context"][0, -3] // 8, 2)

    def test_reference_path(self):
        m = Daughter.load("../ex76")
        ids = torch.tensor([[0, 1, 2, 1, 3]])
        h = hidden(m, ids, False)
        p, c = combine(
            ids, h @ m.unembed.T + m.W["bias"][:5], m._scores(h, "pointer", 2)
        )
        cache = {}
        torch.testing.assert_close(p, m.forward(ids, cache).exp())
        torch.testing.assert_close(c, cache["copy"])
