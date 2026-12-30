"""Unit tests for ex119a shared residual-state writes."""

import unittest

import numpy as np

from run import (
    WEIGHTS_PATH,
    Model,
    arm_a_shared_routed,
    arm_b_residual_logits,
    arm_c_twopass_reread,
    base_prefixes,
    build_condition_pair,
    pass1_state,
    pointer_vector_write,
    unit_rows,
)


class TestEx119a(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS_PATH) as bank:
            cls.model = Model(bank)
            cls.E = unit_rows(bank["embedding"])
        cls.V = len(cls.model.terms)

    def test_pointer_vector_write_edge_cases(self):
        r, m = pointer_vector_write(self.model, np.array([], dtype=int), self.E)
        self.assertEqual(m, 0.0)
        self.assertTrue(np.all(r == 0.0))

        r0, m0 = pointer_vector_write(self.model, np.array([1, 2, 0], dtype=int), self.E)
        self.assertEqual(m0, 0.0)

    def test_arm_a_b_c_normalization_and_preference(self):
        raw = next(base_prefixes(self.V, n=1))
        x_x, x_y, b, d = build_condition_pair(raw, "standard")
        rx, mx, *_ = pass1_state(x_x, self.E)

        rt_a, h_a = arm_a_shared_routed(self.model, x_x, self.E, rx, mx)
        self.assertAlmostEqual(float(rt_a.sum()), 1.0, places=10)
        self.assertEqual(rt_a[0], 0.0)
        self.assertGreater(rt_a[b], rt_a[d])

        base_b, comb_b, fin_b = arm_b_residual_logits(self.model, x_x, self.E, rx, mx)
        for p in (base_b, comb_b, fin_b):
            self.assertAlmostEqual(float(p.sum()), 1.0, places=10)
            self.assertTrue(np.all(p >= 0.0))

        rt_c, h1, h2 = arm_c_twopass_reread(self.model, x_x, self.E, rx, mx)
        self.assertAlmostEqual(float(rt_c.sum()), 1.0, places=10)
        self.assertEqual(rt_c[0], 0.0)
        self.assertGreater(rt_c[b], rt_c[d])


if __name__ == "__main__":
    unittest.main()
