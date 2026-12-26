import unittest
from echo import torch, parts, dot, combine, center, factors


class Echo(unittest.TestCase):
    def test_geometry(self):
        rng = torch.Generator().manual_seed(807)
        q, k, u, v = torch.randn(4, 4, 64, 128, generator=rng, dtype=torch.double)
        a, b = factors(q, k)
        torch.testing.assert_close(dot(q @ a, k @ b), dot(q, k))
        torch.testing.assert_close(parts(q, k, u, v).sum(0), dot(q, k) - dot(u, v))

    def test_future_mask_and_duplicates(self):
        mask = torch.ones(3, 3, dtype=torch.bool).tril()
        scores = torch.ones(1, 3, 3).masked_fill(~mask, -torch.inf)
        self.assertEqual(float(center(scores, mask).abs().sum()), 0)
        p, c = combine(torch.tensor([[0, 1, 0]]), torch.ones(1, 3, 2), scores)
        torch.testing.assert_close(p[0, -1], torch.tensor([0.6, 0.4]))
        self.assertEqual(float(c[0, 0, 1:].sum()), 0)
