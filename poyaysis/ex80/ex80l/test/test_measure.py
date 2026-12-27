import unittest
from measure import Daughter, factors, maps, replace, torch
from geometry import relations, rms_norm


class Heads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m = Daughter.load("../ex76")
        cls.ops = maps(cls.m)
        cls.ids = torch.tensor([cls.m.encode("~春風，舟上明月。")])

    def test_full_rank(self):
        bases = [factors(a, torch.eye(128, dtype=a.dtype)) for a in self.ops]
        changed = replace(self.m, bases, 128, range(4))
        torch.testing.assert_close(self.m.forward(self.ids), changed.forward(self.ids))

    def test_split_scores(self):
        m = self.m
        h = rms_norm(m.embed)
        ids = self.ids[0]
        for i in range(2):
            tables = relations(m, h[None], i, self.ops[i])
            actual = m._scores(h[self.ids], f"layers.0.heads.{i}", i)[0, -1]
            expected = (
                tables["current"][ids[-1], ids]
                + m.W[f"position.{i}"][len(ids) - 1, : len(ids)]
            )
            expected[1:] += tables["previous"][ids[-1], ids[:-1]]
            torch.testing.assert_close(actual, expected)

    def test_projection(self):
        x = rms_norm(self.m.embed)
        for op in self.ops:
            a, b = factors(op, x)
            reconstructed = x @ a[:, :24] @ b[:24]
            error = (x @ op - reconstructed).square().sum()
            torch.testing.assert_close(
                error, torch.linalg.svdvals(x @ op)[24:].square().sum()
            )
