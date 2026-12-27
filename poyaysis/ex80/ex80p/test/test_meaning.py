import unittest
from study_meaning import (
    Daughter,
    CUE,
    END,
    torch,
    manual,
    inputs,
    backgrounds,
    eligible,
    states,
    evaluate,
)


class Meaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.m = Daughter.load("../../ex76")
        cls.hand = manual(cls.m)
        cls.base = backgrounds(cls.m)

    def test_pairs(self):
        self.assertEqual(len(self.hand), 16)
        for pair in self.hand:
            self.assertTrue(eligible(self.m, self.m.encode(pair)))
        self.assertFalse(eligible(self.m, self.m.encode("草木")))

    def test_edit(self):
        m = self.m
        pair = m.encode("酒久")
        ids, x, mask = inputs(m, self.base, pair, self.hand["酒久"], False)
        self.assertTrue(torch.equal(x[:, :CUE], m.embed[ids[:, :CUE]]))
        self.assertTrue(torch.equal(x[:, CUE + 1 :], m.embed[ids[:, CUE + 1 :]]))
        self.assertTrue(torch.equal(ids[::2], ids[1::2]))
        torch.testing.assert_close(x[::4], m.embed[ids[::4]])
        torch.testing.assert_close(x[3::4], m.embed[ids[3::4]])
        w = m.W
        delta = w["input.meaning"][:, :96] @ (
            w["descriptors"][:96, pair[1]] - w["descriptors"][:96, pair[0]]
        )
        torch.testing.assert_close(x[1, CUE] - x[0, CUE], delta)
        for i, row in enumerate(ids):
            self.assertFalse(mask[i // 4, :, row].any())

    def test_unchanged_checkpoint(self):
        m = self.m
        ids, x, mask = inputs(m, self.base, m.encode("夜葉"), self.hand["夜葉"], False)
        ref = m.forward(ids[::4])[:, END]
        z = states(m, x[::4])[:, END] @ m.unembed.T + m.W["bias"][END]

        def odds(v):
            return torch.stack(
                [
                    v.masked_fill(~group, -torch.inf).logsumexp(-1)
                    for group in mask.unbind(1)
                ]
            ).diff(dim=0)

        torch.testing.assert_close(odds(ref), odds(z), rtol=0, atol=1e-12)

    def test_no_input_contrast(self):
        ids, x, mask = inputs(
            self.m, self.base, self.m.encode("酒久"), self.hand["酒久"], True
        )
        self.assertTrue((ids[:, CUE + 1] == self.m.id["。"]).all())
        row = evaluate(self.m, self.m.embed[ids[:8]], mask[:2], True)
        self.assertLess(max(abs(v) for v in row.values()), 1e-12)
