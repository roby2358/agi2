import unittest

import numpy as np

from experiments.span_memory.contrast.consequence.study import construction, record
from experiments.span_memory.contrast.heads import Frames


class Consequence(unittest.TestCase):
    def test_balance_and_holdout(self):
        ids = np.arange(1, 38)
        for world in (0, 1):
            rows = construction(ids, world)
            self.assertEqual(rows.shape, (48, 6))
            for slot in (1, 3):
                values, counts = np.unique(rows[:, slot], return_counts=True)
                self.assertEqual(len(values), 8)
                for value, count in zip(values, counts, strict=True):
                    self.assertEqual(count, 6)
                    events = rows[rows[:, slot] == value, -1]
                    expected = [6] if slot == (1, 3)[world] else [3, 3]
                    self.assertEqual(
                        np.unique(events, return_counts=True)[1].tolist(), expected
                    )
            for i in range(8):
                for j in (i, i ^ 1):
                    prefix = record(ids, i, j, 0)[:-1]
                    self.assertFalse(np.any(np.all(rows[:, :-1] == prefix, axis=1)))

    def test_evidence_reverses(self):
        ids = np.arange(1, 38)
        src = np.array(record(ids, 0, 1, 0)[:-1][::-1])
        for world in (0, 1):
            stable, shift = Frames(construction(ids, world)).evidence(src)
            self.assertEqual(stable[1], stable[3])
            self.assertAlmostEqual(shift[(3, 1)[world]], 0.3)
            self.assertEqual(shift[(1, 3)[world]], 0)
