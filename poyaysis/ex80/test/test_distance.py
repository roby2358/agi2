import unittest

import numpy as np

from distance import Daughter, T, edits, panels, read, states, torch


class Distance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Daughter.load("../ex76")

    def test_matched_panels(self):
        train, _ = panels(self.m, 16, True)
        grid, starts = panels(self.m, 16, False)
        self.assertEqual(
            set(train.flatten().tolist()) & set(grid.flatten().tolist()),
            set(self.m.encode("~，。")),
        )
        for d in range(1, 5):
            row = grid[:, d - 1]
            self.assertTrue(row[:, T - d].eq(self.m.id["，"]).all())
            self.assertTrue(row[:, T].eq(grid[:, 0, T]).all())
            self.assertTrue(row.sort().values.eq(grid[:, 0].sort().values).all())
            self.assertTrue((starts[:, -1] + 5 < T - d).all())

    def test_pointer_matches_checkpoint(self):
        grid, starts = panels(self.m, 16, False)
        ids = grid[:, 1]
        cache = {}
        self.m.forward(ids, cache)
        obs = read(self.m, states(self.m, ids, False)[1], starts)
        for k in range(5):
            expected = cache["copy"][:, -1].gather(1, starts + k + 1).sum(1)
            torch.testing.assert_close(obs[:, k], expected, atol=1e-12, rtol=0)

    def test_erase(self):
        means = torch.tensor(np.random.default_rng(42).normal(size=(4, 128)))
        x = means[[1, 3], None, None, :]
        arms = edits(x, means)
        for name in ("remove2", "remove4"):
            row, d = arms[name]
            torch.testing.assert_close(row[0, -1] + d[0], (means[1] + means[3]) / 2)
