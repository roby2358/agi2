import unittest

import numpy as np

from experiments.span_memory.contrast.heads import Frames


class Contrast(unittest.TestCase):
    def test_consequential_and_incidental_variation(self):
        # Two equally variable positions. Only the third predicts the end.
        rows = [
            np.array([1, a, b, 4, 5, b + 10])
            for a in (2, 6)
            for b in (3, 7)
            for _ in range(4)
        ]
        stable, shift = Frames(rows).evidence(np.array([5, 4, 3, 2, 1]))
        np.testing.assert_allclose(stable, [1, 1, 0.5, 0.5, 1])
        self.assertGreater(shift[2], 0)
        self.assertEqual(shift[3], 0)

    def test_no_duplicate_votes_from_matching_multiple_triples(self):
        frames = Frames([np.arange(1, 7)] * 7)
        self.assertIsNone(frames.evidence(np.arange(5, 0, -1)))
