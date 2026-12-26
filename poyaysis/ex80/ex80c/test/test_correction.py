import unittest
from correction import Daughter, torch, stages, decode, batches


class TestCorrection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Daughter.load("../ex76")
        cls.ids = torch.tensor(
            [cls.m.encode("~春花秋月，春花。"), cls.m.encode("~我愛你，你愛我。")]
        )

    def test_exact(self):
        full = stages(self.m, self.ids)["full"]
        torch.testing.assert_close(
            decode(self.m, full, self.ids),
            self.m.forward(self.ids).exp(),
            rtol=1e-12,
            atol=1e-14,
        )

    def test_causal(self):
        short = self.ids[:, :6]
        prefixes = stages(self.m, short)
        for k, x in stages(self.m, self.ids).items():
            p = decode(self.m, x, self.ids)
            torch.testing.assert_close(p[:, :6], decode(self.m, prefixes[k], short))
            torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, :, 0]))

    def test_target(self):
        row = batches(self.m, self.ids)
        final = self.m.forward(self.ids[:, :-1])[:, -1]
        torch.testing.assert_close(
            torch.tensor(row["full_bits"]),
            -final[torch.arange(2), self.ids[:, -1]]
            / torch.log(torch.tensor(2.0, dtype=torch.double)),
        )
