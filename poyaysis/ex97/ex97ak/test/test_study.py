import unittest
import numpy as np
from study import conditional, cue_shuffle, events


class Destinations(unittest.TestCase):
    def test_line_boundary(self):
        self.assertEqual(
            list(events([0, 7, 8, 1, 9, 10, 11, 12, 1])), [(9, 10, 11, 12)]
        )

    def test_shuffle_only_within_left_token(self):
        a = np.array([9, 7, 9, 11, 7, 11])
        index = cue_shuffle(a, np.random.default_rng(97))
        np.testing.assert_array_equal(a[index], a)
        np.testing.assert_array_equal(np.sort(index), np.arange(len(a)))

    def test_absent_context_falls_back_exactly(self):
        values = conditional(
            np.array([9, 9]),
            np.array([8, 9]),
            np.array([12, 12]),
            np.array([12, 12]),
            np.array([0.25, 0.25]),
        )
        np.testing.assert_allclose(values, [0.25, 0.4])
