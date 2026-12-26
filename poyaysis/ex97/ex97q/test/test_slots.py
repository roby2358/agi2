import unittest
import numpy as np
from contexts import occurrences, slot, features


class Slots(unittest.TestCase):
    def test_gap_excludes_target_and_respects_segments(self):
        rows = [(1, 2, 3), (1, 4, 3)]
        self.assertEqual(
            list(occurrences(rows, 1, 1)), [(1, (1, 3), 2), (4, (1, 3), 4)]
        )
        mat, stats = slot(rows, 1, 1)
        self.assertEqual(stats["shared"], 1)
        self.assertEqual(mat.shape, (6, 1))
        self.assertEqual(list(occurrences(rows, 3, 0)), [])

    def test_repeated_single_filler_rejected(self):
        m, d = slot([(1, 2, 3)] * 3, 1, 1)
        self.assertEqual(d["shared"], 0)
        self.assertEqual(m.shape, (9, 0))

    def test_adaptive_weights(self):
        rows = [(1, 2, 3), (1, 4, 3), (1, 5, 6)]
        a, _ = slot(rows, 1, 0)
        b, _ = slot(rows, 1, 1)
        self.assertAlmostEqual(a[1, 0], 3 / 7)
        self.assertAlmostEqual(b[1, 0], 4 / 6)
        mat = features([a, b], np.concatenate(rows), 7).toarray()
        np.testing.assert_allclose(mat[2], mat[4])
        self.assertGreater(mat[2, 1], mat[5, 1])
