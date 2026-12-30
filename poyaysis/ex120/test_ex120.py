"""Unit tests for ex120 in-model suppression."""

import unittest

import numpy as np

from run import (
    WEIGHTS_PATH,
    Model,
    base_prefixes,
    build_condition_pair,
    event_saturation_factor,
    incompatible_erase_vector,
    predict_with_suppression,
)


class TestEx120(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS_PATH) as bank:
            cls.m_off = Model(bank, event_weight=0.0)
            cls.m_on = Model(bank, event_weight=0.20)
        cls.V = len(cls.m_on.terms)

    def test_incompatible_erase_reduces_incomp_more_than_unrelated(self):
        raw = next(base_prefixes(self.V, n=1))
        x_x, _, b, d = build_condition_pair(raw, "standard")
        u = int(x_x[-30])
        r_inc, has_inc = incompatible_erase_vector(self.m_on, x_x)
        self.assertEqual(has_inc, 1.0)
        p0, _ = predict_with_suppression(self.m_on, x_x, incomp_lambda=0.0)
        p2, _ = predict_with_suppression(self.m_on, x_x, incomp_lambda=2.0)
        self.assertAlmostEqual(float(p2.sum()), 1.0, places=10)
        self.assertEqual(p2[0], 0.0)
        self.assertLess(p2[d], p0[d])

    def test_saturation_damps_recent_exact_repeat(self):
        raw = next(base_prefixes(self.V, n=1))
        x_x, _, b, _ = build_condition_pair(raw, "standard")
        # b is at x_x[-16], which is inside recent_window=32 -> should damp!
        r, m, _ = self.m_on.event_state(x_x)
        self.assertEqual(event_saturation_factor(self.m_on, x_x, r, m, recent_window=32), 0.0)
        # If recent_window=8, b at -16 is outside -> should NOT damp!
        self.assertEqual(event_saturation_factor(self.m_on, x_x, r, m, recent_window=8), 1.0)


if __name__ == "__main__":
    unittest.main()
