import unittest
import numpy as np
from study import compatible, score


class PairTest(unittest.TestCase):
    a = (1, [3], [4, 5], 6)
    b = (4, [7], [8, 9], 10)

    def test_both_plans_absent(self):
        self.assertTrue(compatible(self.a, self.b))
        self.assertFalse(compatible(self.a, (4, [7], [8, 6], 10)))
        self.assertFalse(compatible(self.a, (4, [6], [8, 9], 10)))

    def test_remove_overlap(self):
        self.assertIsNone(score((1, [4, 8], [4, 5], 6), self.b, np.eye(11), True))

    def test_swapped_plan_reverses_preference(self):
        topics = np.eye(11)
        topics[6] = topics[4]
        topics[10] = topics[8]
        np.testing.assert_allclose(score(self.a, self.b, topics, False), [0.5, 1, 0, 1])
