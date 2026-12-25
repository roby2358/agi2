import unittest
import torch
from address import raw, solve, moments
from shared import features, attention


class Address(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.net = torch.jit.load("../ex88/build/loop.pt")
        cls.tied = torch.jit.load("build/shared.pt")

    def test_solution_against_explicit_pairs(self):
        ids = torch.arange(32).reshape(1, -1)
        w = self.net.w
        u = self.tied.basis[:, :4]
        states = [w["embed"][ids], self.net(ids)[1][1]]
        stats = []
        rows = []
        targets = []
        for phase, x in enumerate(states):
            stats.append(moments(w, x, ids, phase, u))
            z = features(x, u)[0]
            rows.append(torch.einsum("ia,jb->ijab", z, z).reshape(-1, 25))
            targets.append(raw(w, x, ids, phase)[0].flatten(1).T)
        direct = torch.linalg.lstsq(torch.cat(rows), torch.cat(targets)).solution
        torch.testing.assert_close(solve(stats), direct.T.reshape(4, 5, 5))

    def test_no_old_scores(self):
        self.assertFalse({"state_scores", "token_scores"} & self.tied.w.keys())
        self.assertEqual(self.tied.forms.shape, (4, 33, 33))
        self.assertEqual(self.tied.basis.numel() + self.tied.forms.numel(), 8452)

    def test_attention_causality(self):
        ids = torch.arange(128).reshape(1, -1)
        x = self.net.w["embed"][ids]
        a = attention(x, self.tied.basis, self.tied.forms, self.tied.w["position"])
        self.assertEqual(a.triu(1).abs().max(), 0)
        torch.testing.assert_close(a.sum(-1), torch.ones_like(a[..., 0]))
        torch.testing.assert_close(self.tied(ids)[0][:, :17], self.tied(ids[:, :17])[0])

    def test_same_state_same_addresses(self):
        ids = torch.arange(32).reshape(1, -1)
        x = self.net.w["embed"][ids]
        # The serialized attention function consumes no token IDs or phase.
        self.assertNotIn("token_scores", str(self.tied.step.graph))
        args = (self.tied.basis, self.tied.forms, self.tied.w["position"])
        a = attention(x, *args)
        self.assertFalse(torch.allclose(a, attention(x.flip(1), *args)))
