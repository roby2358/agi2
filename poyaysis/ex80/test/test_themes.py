import unittest

import numpy as np

from themes import CUE, PAIRS, READ, Daughter, effect, logits, stimuli, torch


class Themes(unittest.TestCase):
    def test_cue_positions_and_uncopied_odds(self):
        m = Daughter.load("../ex76")
        grid = stimuli(m, 4)
        for p in PAIRS:
            grid[:, :, :, CUE] = m.encode(p[0][0] + p[1][0])
            self.assertFalse(np.isin(grid, m.encode(p[0][1:] + p[1][1:])).any())
        np.testing.assert_array_equal(
            np.sort(grid[:, 0], axis=-1), np.sort(grid[:, 1], axis=-1)
        )
        self.assertTrue((grid[:, 0, :, 8] == m.id["，"]).all())
        self.assertTrue((grid[:, 1, :, 7] == m.id["，"]).all())
        z = logits(m, grid)
        full = m.forward(torch.tensor(grid.reshape(-1, 22)))[:, READ].reshape_as(z[0])
        for p in PAIRS:
            np.testing.assert_allclose(
                effect(m, z, p)[0], effect(m, full.expand_as(z), p)[0], atol=1e-12
            )
        grid[:, :, :, CUE] = m.id["春"]
        np.testing.assert_allclose(effect(m, logits(m, grid), PAIRS[0]), 0, atol=1e-12)
