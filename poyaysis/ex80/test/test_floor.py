import unittest

from floor import V, fit, lookup, pairs, torch


class FloorTest(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[0, 3, 4, 3], [0, 4, 3, 5]])
        g = torch.Generator().manual_seed(1)
        self.p = torch.rand(2, 4, V, dtype=torch.float64, generator=g)
        self.p /= self.p.sum(-1, keepdim=True)

    def test_matches_direct_average(self):
        table = fit(self.ids, self.p)
        flat = self.p.reshape(-1, V)
        c = self.ids.reshape(-1)
        one = (flat[c == 3].sum(0) + 4 * flat.mean(0)) / (3 + 4)
        # 4 then 3 occurs at (0, 3) and (1, 2).
        two = (self.p[0, 3] + self.p[1, 2] + 2 * one) / (2 + 2)
        got, seen = lookup(table, self.ids)
        self.assertTrue(seen.all())
        torch.testing.assert_close(table[0][3], one)
        torch.testing.assert_close(got[0, 3], two)
        torch.testing.assert_close(got[1, 2], two)

    def test_unseen_pair_uses_last_character(self):
        table = fit(self.ids, self.p)
        got, seen = lookup(table, torch.tensor([[5, 3]]))
        self.assertFalse(seen.any())
        torch.testing.assert_close(got[0], table[0][[5, 3]])

    def test_pairs_mark_the_start(self):
        self.assertEqual(pairs(self.ids)[0].tolist()[:2], [V * V, 3])


if __name__ == "__main__":
    unittest.main()
