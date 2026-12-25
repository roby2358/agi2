import unittest
import torch
from values import factors, truncate, programs, interval, writes, inputs, tables


class Compression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m, ids, cls.group = inputs()
        cls.data = tables(cls.m, cls.group)
        cls.delta = cls.data[1][1]
        cls.arms = {n: (c, v) for n, c, v in programs(cls.data, cls.group)}

    def test_svd(self):
        parts = factors(self.delta)
        torch.testing.assert_close(truncate(parts, 128), self.delta)
        energy = parts[0].square().sum(1)
        self.assertAlmostEqual(
            float((truncate(parts, 8) - self.delta).square().sum()),
            float(energy[:, 8:].sum()),
            places=9,
        )

    def test_cost_and_rank(self):
        for name, rank, cost in [
            ("rank8", 8, 2 * 8 * (384 + 128)),
            ("shared-code", 12, 12 * (384 + 256)),
            ("shared-output", 9, 9 * (768 + 128)),
        ]:
            n, v = self.arms[name]
            self.assertEqual(n, cost)
            self.assertLessEqual(n, self.arms["shipped"][0])
            d = v - self.data[1][0]
            if name == "shared-code":
                d = torch.cat(d.unbind(), 1)
            if name == "shared-output":
                d = d.flatten(0, 1)
            self.assertTrue((torch.linalg.matrix_rank(d, atol=1e-9) == rank).all())

    def test_independent_heads(self):
        for i in range(2):
            v = self.arms[f"compress-{i}"][1]
            torch.testing.assert_close(v[i], self.arms["rank8"][1][i])
            torch.testing.assert_close(v[1 - i], self.arms["exact-values"][1][1 - i])

    def test_mix_then_expand(self):
        ids = torch.tensor([[0, 1, 3], [4, 5, 6]])
        weights = torch.tensor([[[0.1, 0.2, 0.7]]], dtype=torch.double).expand(
            2, -1, -1
        )
        code, axes = factors(self.delta)
        reduced = torch.stack(
            [(weights @ c[ids][..., :8]) @ u[:8] for c, u in zip(code, axes)]
        )
        expected = writes([weights, weights], truncate((code, axes), 8), ids)
        torch.testing.assert_close(reduced, expected)

    def test_paired_interval(self):
        a = torch.ones(6, 5, dtype=torch.double)
        self.assertEqual(interval(a, a.bool()), [1, 1, 1])

    def test_neighbor_identity(self):
        from values import probe

        for d in self.delta:
            row = probe(d, d, self.group["labels"], self.m.vocab)
            self.assertEqual(row["preserved"], 1)
            self.assertEqual(row["n"], 380)
