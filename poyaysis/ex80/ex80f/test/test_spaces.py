import unittest
from spaces import torch, fit_maps


class Reconstruction(unittest.TestCase):
    def test_orthogonal_read_and_write(self):
        torch.manual_seed(806)
        x = torch.randn(200, 48, dtype=torch.double)
        f = torch.eye(48, dtype=x.dtype)[:, :10]
        y = x @ f @ f.roll(20, 0).T
        models, q, b, r = fit_maps(x, y, f, torch.randperm(len(x)))
        torch.testing.assert_close(x @ models["separate"], y)
        torch.testing.assert_close(x @ models["fixed"], y)
        torch.testing.assert_close(x @ models["descriptor"], torch.zeros_like(y))
        torch.testing.assert_close(x @ q @ b, y @ r)
        self.assertGreater((x @ models["shuffled"] - y).norm(), y.norm() / 2)
