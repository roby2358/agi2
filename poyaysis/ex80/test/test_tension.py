import unittest

import numpy as np

from tension import CUES, Daughter, measure, pair_types, states, torch


class Interaction(unittest.TestCase):
    def test_balance(self):
        i, j, labels = pair_types()
        self.assertEqual(len(set(CUES)), len(CUES))
        self.assertTrue((i != j).all())
        for name in ("similar", "contrast", "unrelated"):
            for side in (i, j):
                n = np.bincount(side[labels == name], minlength=len(CUES))
                self.assertTrue((n == n[0]).all())
                self.assertGreater(n[0], 0)

    def test_null_and_replay(self):
        m = Daughter.load("../ex76")
        ids = torch.tensor(np.load("build/select.npz")["ids"][:4, :16])
        base = states(m, ids)
        a, b = [t[:, -1] for t in base[1:]]
        measure(m, ids, base, a, b, True)
        result = measure(m, ids, base, a, b * 0, False)
        for key in ("interaction", "ff_effect", "softmax_only", "norm_pointer_effect"):
            self.assertLess(result[key].max().item(), 1e-12)
