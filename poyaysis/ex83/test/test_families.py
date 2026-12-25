import unittest

from families import Daughter, center_by_id, intervene, select, torch
from recognition import neighbors, matched


class Families(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Daughter.load("../ex76")

    def test_center_by_id(self):
        x = torch.tensor([[2.0, 5.0], [7.0, 8.0], [4.0, 1.0]])
        ids = torch.tensor([2, 8, 2])
        expected = torch.tensor([[-1.0, 2.0], [0.0, 0.0], [1.0, -2.0]])
        torch.testing.assert_close(center_by_id(x, ids), expected)

    def test_selection(self):
        for layer in range(2):
            w = self.m.W[f"layers.{layer}.second"]
            positive, negative = neighbors(w)
            for u in (33, 43, 85, 58, 78):
                near, control, cos = select(w, u, w.norm(dim=0))
                self.assertEqual(len(set(near + control + [u])), 13)
                self.assertEqual(positive[u].tolist(), near[:3])
                self.assertEqual(negative[u].tolist(), near[3:])
                self.assertTrue((cos[near[:3]] > 0).all())
                self.assertTrue((cos[near[3:]] < 0).all())

    def test_replace_preserves_norm_and_activation(self):
        key = "layers.0.second"
        w = self.m.W[key].clone()
        ids = torch.tensor([self.m.encode("~我愛你，你愛我。")])
        cache = {}
        self.m.forward(ids, cache)
        for u in (115, 122):
            variant = intervene(self.m, 0, 33, [], u)
            other = {}
            variant.forward(ids, other)
            torch.testing.assert_close(cache["layers.0.mlp"], other["layers.0.mlp"])
            new = variant.W[key][:, 33]
            torch.testing.assert_close(new.norm(), w[:, 33].norm())
            self.assertGreater(float(new @ w[:, 33]), 0)
        torch.testing.assert_close(w, self.m.W[key])

    def test_controlled_queries(self):
        panels = matched(self.m)
        a, b = panels["opening"]
        torch.testing.assert_close(a[:, -1], b[:, -1])
        torch.testing.assert_close(a.sort().values, b.sort().values)
        a, b = panels["induction"]
        torch.testing.assert_close(a[:, [5, 15, -1]], b[:, [5, 15, -1]])

    def test_input_matching(self):
        from recognition import match_inputs
        import numpy as np

        w = self.m.W["layers.0.second"]
        positive, negative = neighbors(w)
        x = torch.nn.functional.normalize(self.m.W["layers.0.first"])
        cosine = (x @ x.T).numpy()
        a, b, c = match_inputs(cosine, positive, negative)
        self.assertTrue(a)
        self.assertLessEqual(np.abs(cosine[a, b] - cosine[a, c]).max(), 0.01)
        self.assertTrue(
            all(
                i != j and j not in positive[i] and j not in negative[i]
                for i, j in zip(a, c)
            )
        )

    def test_recognition_only(self):
        from swap import replace

        rms = torch.ones(128)
        rms[58] = 2
        other = replace(self.m, rms, 58, 123, "recognition")
        torch.testing.assert_close(
            other.W["layers.1.first"][58], 2 * self.m.W["layers.1.first"][123]
        )
        torch.testing.assert_close(
            other.W["layers.1.second"], self.m.W["layers.1.second"]
        )
