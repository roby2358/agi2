import unittest

import numpy as np

from experiments.relations.joint.study import count_blocks


class JointCounts(unittest.TestCase):
    def test_four_blocks(self):
        row = np.array([1, 2, 3, 4])
        ids, counts = count_blocks([row, row], 5)
        a, b = 5 + ids[1, 2], 5 + ids[3, 4]
        self.assertEqual(counts[2, 3], 2)
        self.assertEqual(counts[2, b], 2)
        self.assertEqual(counts[a, 3], 2)
        self.assertEqual(counts[a, b], 2)
        self.assertEqual(counts[a, 5 + ids[2, 3]], 0)
        self.assertEqual(counts[4, 1], 0)
        self.assertEqual(counts.sum(), 16)

    def test_unknown_breaks_edges(self):
        row = np.array([1, 2, 0, 3, 4])
        ids, counts = count_blocks([row, row], 5)
        self.assertEqual(len(ids), 2)
        self.assertEqual(counts.sum(), 4)
