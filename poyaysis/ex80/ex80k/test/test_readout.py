import unittest

from readout import Daughter, absent, condition, matches, swap, terms, torch


class TestReadout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Daughter.load("../ex76")

    def test_exact_on_absent(self):
        m = self.m
        ids = torch.tensor(
            [m.encode("~我愛月。月愛我。"), m.encode("~你愛花。花愛我。")]
        )
        mask = absent(m, ids)
        self.assertTrue(mask[0, 0, m.id["月"]])
        self.assertFalse(mask[0, 3, m.id["月"]])
        word, desc, _ = terms(m, ids)
        logits = word + desc + m.W["bias"][: ids.size(1)]
        torch.testing.assert_close(
            condition(logits, mask), condition(m.forward(ids), mask), atol=1e-11, rtol=0
        )

    def test_pair_controls(self):
        ids = torch.tensor([[0] * 7 + [2], [1] * 7 + [2], [3] * 7 + [4], [3] * 7 + [4]])
        i, t = matches(ids)
        self.assertEqual(i.tolist(), [0, 1])
        self.assertEqual(t.tolist(), [7, 7])
        self.assertTrue(torch.equal(ids[i, t], swap(ids[i, t])))
        self.assertTrue(torch.equal(swap(swap(i)), i))
