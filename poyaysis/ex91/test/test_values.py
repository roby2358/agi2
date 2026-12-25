import unittest
import torch
from study import load, build, features, values, original_values


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, ids = load()
        cls.old = torch.jit.load("../ex88/build/loop.pt")
        cls.ids = ids[:4]
        cls.rules = build(cls.model, cls.old, ids[:12])

    def test_budget(self):
        for key, (basis, temp, out) in self.rules.items():
            self.assertLessEqual(basis.numel() + out.numel() + int(key == "E"), 33024)
            self.assertEqual(tuple(out.shape), (85, 256))

    def test_prototypes(self):
        x = torch.randn(2, 3, 129, dtype=torch.double)
        for name in ("D", "E"):
            basis, scale, _ = self.rules[name]
            a = features(x, name, basis, scale)
            torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))
            self.assertTrue((a >= 0).all())
            if name == "D":
                self.assertTrue((a == a.round()).all())

    def test_shared_phase_blind(self):
        x = self.model.w["embed"][self.ids]
        for name in "ABCDE":
            a, b = [
                values(self.model, self.old, self.ids, x, i, self.rules, name)
                for i in range(2)
            ]
            torch.testing.assert_close(a, b)

    def test_reference(self):
        ids = self.ids
        x = self.old.w["embed"][ids]
        for i in range(2):
            expected = original_values(self.old.w, x, ids, i)
            torch.testing.assert_close(
                values(self.model, self.old, ids, x, i, self.rules, "F"), expected
            )
            x = self.old(ids)[1][1]
