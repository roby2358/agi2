import unittest

from continuity import prompts
from induction import ARMS, Daughter, Intervention, MatchedPointer, probes, torch


class InductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Daughter.load("../ex76")
        cls.ids = prompts(cls.model)[:12]

    def test_counterfactuals(self):
        x, y = probes(self.model)
        self.assertTrue(torch.equal(x[:, 4], x[:, -1]))
        self.assertTrue(torch.equal(y[:, 14], y[:, -1]))
        self.assertTrue(torch.equal(x[:, [5, 15]], y[:, [5, 15]]))
        self.assertTrue(torch.equal(x.sort(1).values, y.sort(1).values))

    def test_copy_mass(self):
        def mass(m):
            cache = {}
            p = m.forward(self.ids, cache).exp()
            torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, :, 0]))
            return cache["copy"].sum(-1)

        baseline = mass(self.model)
        torch.testing.assert_close(mass(MatchedPointer(self.model)), baseline)
        self.assertEqual(
            mass(Intervention(self.model, *ARMS["no_copy"])).max().item(), 0
        )

    def test_isolation(self):
        orig = self.model.forward(self.ids)
        m = Intervention(self.model, *ARMS["heads_cut"])
        self.assertTrue(torch.equal(m.W["pointer.k"], self.model.W["pointer.k"]))
        self.assertFalse(torch.equal(m.forward(self.ids), orig))
        torch.testing.assert_close(self.model.forward(self.ids), orig)
