import unittest

import numpy as np

from prediction_slots import ARMS, Daughter, ablate, clauses, controls, slot_rows


class PredictionSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Daughter.load("../ex76")

    def test_distinct_and_causal(self):
        ids, starts = clauses(self.m, 16)
        self.assertTrue(np.isin(np.diff(starts), [6, 7, 8, 9]).all())
        for row in ids:
            self.assertEqual(len(set(row)), 31)
        raw, total, mass = slot_rows(self.m, ids, starts)
        self.assertEqual(raw.shape, (16, 5, 5, 5))
        self.assertTrue((raw.sum(-1) <= total + 1e-12).all())
        np.testing.assert_allclose(mass[:, :4], 1, atol=1e-12)
        self.assertTrue((mass[:, 4] < 1).all())
        for i in range(len(ids)):
            ids[i, starts[i, -1] + 1 :] = 0
        np.testing.assert_allclose(
            raw[:, :, 0], slot_rows(self.m, ids, starts)[0][:, :, 0]
        )

    def test_delimiters(self):
        for width in (2, 3):
            self.check_offsets(width)

    def check_offsets(self, width):
        for k, (grid, j, t) in enumerate(controls(self.m, 8, width), 1):
            for i in range(len(t)):
                for a in range(width):
                    for b in range(width):
                        row = grid[i, a, b]
                        start = j - k - b
                        end = t[i] - k + 1 - a
                        self.assertEqual(row[start], self.m.id["，"])
                        self.assertEqual(row[end], self.m.id["。"])
                        self.assertIn(start - 1, range(5, 9))
                        self.assertIn(end - start, range(8 - width, 8 + width))
                        self.assertEqual(row[t[i]] == self.m.id["。"], k + a == 1)
                        for index in (2, j) if k == 1 else (2, j, t[i]):
                            self.assertEqual(row[index], grid[i, 0, 0, index])

    def test_cut_is_local(self):
        cut = ablate(self.m, ARMS["L0"])
        for key, w in self.m.W.items():
            if key.startswith("layers.0.") and key.endswith(".k"):
                self.assertTrue(cut.W[key][:64].eq(0).all())
                self.assertTrue(w[:64].ne(0).any())
                self.assertTrue(cut.W[key][64:].equal(w[64:]))
            else:
                self.assertTrue(cut.W[key].equal(w))
