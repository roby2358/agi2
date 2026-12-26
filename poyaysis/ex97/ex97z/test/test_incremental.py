import unittest
import numpy as np
from study import (
    buffer_all,
    buffer_residual,
    consolidate,
    empty,
    head,
    late,
    stream,
    update,
)


class Incremental(unittest.TestCase):
    def test_repeated_counts_without_truncation(self):
        events = [(0, 1), (0, 1), (0, 2), (2, 1), (0, 1), (1, 0)]
        expected = np.log([[1, 4, 2], [2, 1, 1], [1, 2, 1]])
        expected -= expected.mean(1, keepdims=True)
        for order in (events, reversed(events)):
            state, n = stream(order, 3, 3)
            self.assertEqual(n, 4)
            np.testing.assert_allclose(head(state), expected, atol=1e-12)

    def test_one_update_matches_dense_truncation(self):
        state = empty(5)
        rng = np.random.default_rng(97)
        prev = np.zeros((5, 5))
        for _ in range(8):
            x, y = rng.normal(size=(2, 5))
            u, s, v = np.linalg.svd(prev + np.outer(x, y))
            prev = (u[:, :2] * s[:2]) @ v[:2]
            state = update(state, x, y, 2)
            np.testing.assert_allclose(head(state), prev, atol=1e-12)

    def test_partial_buffer_is_flushed(self):
        a, b, c = np.eye(3)
        state = consolidate([(a, a), (b, 2 * b), (c, 4 * c)], 3, 2, 2, 2, buffer_all)
        np.testing.assert_allclose(head(state), np.diag([0, 2, 4]), atol=1e-12)

    def test_buffered_sum_with_overlapping_directions(self):
        rng = np.random.default_rng(97)
        updates = rng.normal(size=(9, 2, 4))
        expected = sum(np.outer(x, y) for x, y in updates)
        np.testing.assert_allclose(
            head(consolidate(updates, 4, 4, 3, 3, buffer_all)), expected, atol=1e-12
        )

    def test_residual_accounts_for_every_update_before_overflow(self):
        main = pending = empty(6)
        total = np.zeros((6, 6))
        for x, y in np.random.default_rng(97).normal(size=(5, 2, 6)):
            main, pending = buffer_residual(main, pending, x, y, 2, 3)
            total += np.outer(x, y)
            actual = head(main)
            if pending[1].size:
                actual += head(pending)
            np.testing.assert_allclose(actual, total, atol=1e-12)

    def test_late_direction(self):
        r = late()
        np.testing.assert_allclose(r["separate"], [3, 0])
        np.testing.assert_allclose(r["together"], [0, 5])
        np.testing.assert_allclose(r["buffer_2"], r["separate"])
        np.testing.assert_allclose(r["buffer_5"], r["together"])
        np.testing.assert_allclose(r["residual_5"], r["together"])
        np.testing.assert_allclose(r["batch"], r["together"])
