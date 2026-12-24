import unittest

import numpy as np

from alignment import CONTROL, QUERY, SOURCE, Daughter, contrasts, probes


class Alignment(unittest.TestCase):
    def test_grid(self):
        m = Daughter.load("../ex76")
        grid = probes(m, 8)
        for pos in [SOURCE, QUERY, CONTROL]:
            self.assertTrue((grid[..., pos] == grid[:, 0, 0, pos, None, None]).all())
        for q in range(5):
            for s in range(5):
                marks = np.isin(grid[:, q, s], m.encode("。，"))
                self.assertTrue(marks[:, QUERY - q - 1].all())
                self.assertTrue(marks[:, SOURCE - s - 1].all())
                self.assertTrue((marks.sum(1) == 2).all())

    def test_additive_preferences_cancel(self):
        rng = np.random.default_rng(1)
        scores = rng.normal(size=(8, 4, 1, 5)) + rng.normal(size=(8, 4, 5, 1))
        for key in ("match", "third", "interior", "opening_interaction"):
            np.testing.assert_allclose(contrasts(scores)[key], 0, atol=1e-12)
        scores[..., 2, 2] += 1
        np.testing.assert_allclose(contrasts(scores)["third"], 1)
        np.testing.assert_allclose(contrasts(scores)["interior"], 0.25)
        np.testing.assert_allclose(contrasts(scores)["match"], 0.2)
