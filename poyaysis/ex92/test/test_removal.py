import unittest
import torch
from study import removal, rms, policies


class Removal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = torch.jit.load("../ex90/build/structural.pt")
        cls.ids = torch.arange(384).reshape(6, 64)
        cls.methods, cls.params = policies(cls.model, cls.ids)

    def test_fit(self):
        rng = torch.Generator().manual_seed(92)
        x = torch.randn(4, 100, 16, dtype=torch.double, generator=rng)
        u, r, s = removal(x[:3], x[3])
        self.assertTrue(((r >= 0) & (r <= 1)).all())
        torch.testing.assert_close(u.T @ u, torch.eye(16, dtype=torch.double))
        target = torch.zeros_like(x[:3])
        target[2] = x[3]
        loss = lambda a: (target - a).square().sum()
        self.assertLessEqual(loss((x[:3] @ u * r) @ u.T), loss(x[:3] * s) + 1e-10)

    def test_ceiling(self):
        x = self.model.w["embed"][self.ids]
        y = self.methods["ceiling"](x, 5 * x)
        self.assertLessEqual(float(rms(y).max()), self.params["ceiling"] + 1e-12)
        torch.testing.assert_close(self.methods["ceiling"](x, x * 0.001), x * 0.001)

    def test_rotation(self):
        x = torch.eye(128, dtype=torch.double)
        spectra = [
            torch.linalg.eigvalsh(-self.methods[k](x, torch.zeros_like(x)))
            for k in ("selective", "random")
        ]
        torch.testing.assert_close(*spectra)

    def test_prefix(self):
        x = self.model.w["embed"][self.ids]
        for rule in self.methods.values():
            expected = rule(x, self.model.block(x))[:, :17]
            actual = rule(x[:, :17], self.model.block(x[:, :17]))
            torch.testing.assert_close(actual, expected)
