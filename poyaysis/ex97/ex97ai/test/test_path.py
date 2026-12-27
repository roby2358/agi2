import unittest

import numpy as np
from scipy.sparse import csr_matrix

from study import route, wave


class RoutingTest(unittest.TestCase):
    def test_goal_requires_a_detour(self):
        counts = np.array([[0, 9, 1], [0, 0, 0], [0, 1, 0]])
        reach = wave(csr_matrix(counts > 0), 1, 2)
        self.assertEqual(route(counts, 0, 1, 2), [0, 1])
        self.assertEqual(route(counts, 0, 1, 2, reach), [0, 2, 1])
        self.assertFalse(reach[2, 2])
        self.assertEqual(route(counts, 2, 1, 2, reach), [2])
