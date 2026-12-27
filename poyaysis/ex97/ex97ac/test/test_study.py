import unittest
import numpy as np
import model
from study import compile_tables, gains, gated_loop, repeatability


class Significance(unittest.TestCase):
    def test_collision(self):
        ids, r = repeatability(
            np.array([1, 1, 1, 2, 3, 4, 0]),
            np.array([5, 6, 5, 6, model.NL, model.START, 5]),
        )
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_allclose(r, [1 / 11, 0])

    def test_broad_prefix(self):
        topics = np.eye(8)
        ids = np.array([[2, 2, 2, 2, 2, 2, 3, 4]])
        tables = compile_tables([ids[0]])
        original = gains(ids, topics, tables)
        np.testing.assert_allclose(original[2, 0, :5], 0.5)
        self.assertEqual(original[2, 0, 5], 1.5)
        np.testing.assert_array_equal(
            gains(ids[:, :6], topics, tables), original[:, :, :6]
        )

    def test_only_write_changes(self):
        weights = model.load("loop")
        ids = np.array([[0, 13, 7, 345, 1, 5, 2, 104]])
        gain = np.ones((3, *ids.shape), "f")
        ref, maps, trace = model.recurrent(ids, weights)
        reproduced = gated_loop(ids, weights, gain)[0]
        np.testing.assert_array_equal(ref, reproduced)
        states, modified, fixed = gated_loop(ids, weights, gain * 0.5)
        np.testing.assert_array_equal(fixed, trace)
        np.testing.assert_array_equal(modified, maps)
        self.assertGreater(np.abs(states - ref).max(), 0)
