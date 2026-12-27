import unittest

import numpy as np

from ex97af.study import count_two


class LagTest(unittest.TestCase):
    def test_pairs_count_twice_without_crossing_poems_or_lines(self):
        poems = [np.array([0, 6, 7, 8, 1, 6, 2, 8]), np.array([9, 10])]
        counts = count_two(poems, 11)
        self.assertEqual(counts[6, 8], 2)
        self.assertEqual(counts.sum(), 2)
