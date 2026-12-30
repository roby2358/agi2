"""Unit tests for ex119 mathematical invariants, edge cases, and baseline reproduction."""

import unittest

import numpy as np

from run import (
    EPS,
    ROUTED,
    WEIGHTS_PATH,
    Model,
    apply_route,
    arm1_exact_route,
    arm2_direct_route,
    arm3_decode_route,
    base_prefixes,
    build_condition_pair,
    combine,
    pass1_state,
    softmax,
    unit_rows,
)


class TestEx119(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS_PATH) as bank:
            cls.model = Model(bank)
            cls.E = unit_rows(bank["embedding"])
        cls.V = len(cls.model.terms)

    def test_valid_occurrence_bounds_overlapping_and_latest(self):
        # Overlapping triple: [1, 2, 1, 2, 1, 2] -> query (1, 2)
        # Valid i in {1, 2, 3, 4}: (1,2)->1 at i=1, (2,1)->2 at i=2, (1,2)->1 at i=3, (2,1)->2 at i=4
        x = np.array([1, 2, 1, 2, 1, 2], dtype=int)
        r, m, w, succ, c = pass1_state(x, self.E)
        self.assertEqual(len(w), 4)
        self.assertAlmostEqual(m, float(w.sum()), places=12)
        self.assertGreater(m, 0.99)
        # Exact match for (1, 2) -> 1 occurs at i=1 and i=3
        rt1, m1 = arm1_exact_route(x, self.V)
        self.assertEqual(m1, 1.0)
        self.assertAlmostEqual(rt1[1], 1.0, places=12)

    def test_short_unknown_and_empty_abstention(self):
        for x in (
            np.array([], dtype=int),
            np.array([5], dtype=int),
            np.array([5, 6], dtype=int),
            np.array([5, 6, 0], dtype=int),
            np.array([5, 0, 6], dtype=int),
            np.array([0, 5, 6, 7], dtype=int),  # only triple (5,6,7) has left=5, wait: (0,5,6) invalid, (5,6,7) valid
        ):
            r, m, w, succ, c = pass1_state(x, self.E)
            if len(x) < 4:
                self.assertEqual(m, 0.0)
                self.assertTrue(np.all(r == 0.0))
                rt3 = arm3_decode_route(x, self.E, r, m, self.V)
                self.assertEqual(rt3.sum(), 0.0)

        # Explicitly all-invalid triples with known query
        x_inv = np.array([0, 5, 0, 6, 7], dtype=int)
        r, m, w, succ, c = pass1_state(x_inv, self.E)
        self.assertEqual(m, 0.0)
        self.assertEqual(len(w), 0)

    def test_softmax_stability_and_route_invariants(self):
        p = softmax([1000.0, 1001.0, -1000.0])
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertAlmostEqual(float(p.sum()), 1.0, places=12)

        raw = next(base_prefixes(self.V, n=1))
        x_x, _, _, _ = build_condition_pair(raw, "standard")
        base, reads = self.model.inspect(x_x)
        r, m, w, succ, _ = pass1_state(x_x, self.E)
        rt2 = arm2_direct_route(w, succ, self.V)
        rt3 = arm3_decode_route(x_x, self.E, r, m, self.V)
        for rt in (rt2, rt3):
            self.assertAlmostEqual(float(rt.sum()), m, places=10)
            self.assertTrue(np.all(rt >= 0.0))
            self.assertEqual(rt[0], 0.0)
            for alloc in (0.10, 0.16):
                comb, fin = apply_route(self.model, x_x, base, reads, rt, alloc)
                self.assertAlmostEqual(float(comb.sum()), 1.0, places=10)
                self.assertAlmostEqual(float(fin.sum()), 1.0, places=10)

    def test_fallback_identity_at_zero_participation(self):
        raw = next(base_prefixes(self.V, n=1))
        base, reads = self.model.inspect(raw)
        native = self.model.predict(raw)
        _, fb = apply_route(
            self.model, raw, base, reads, np.zeros(self.V), 0.10, fallback_m=0.0
        )
        np.testing.assert_allclose(fb, native, atol=1e-12)
        _, fb_eps = apply_route(
            self.model, raw, base, reads, np.zeros(self.V), 0.10, fallback_m=EPS * 0.5
        )
        np.testing.assert_allclose(fb_eps, native, atol=1e-12)

    def test_zero_and_swap_interventions(self):
        raw = next(base_prefixes(self.V, n=1))
        x_x, x_y, b, d = build_condition_pair(raw, "standard")
        rx, mx, *_ = pass1_state(x_x, self.E)
        ry, my, *_ = pass1_state(x_y, self.E)

        # Zero r -> uniform conditional decode over unique known prefix IDs
        rt_zero = arm3_decode_route(x_x, self.E, np.zeros_like(rx), mx, self.V)
        self.assertAlmostEqual(rt_zero[b], rt_zero[d], places=12)

        # Intact prefers b; swapped (ry injected into x_x) prefers d
        rt_intact = arm3_decode_route(x_x, self.E, rx, mx, self.V)
        rt_swap = arm3_decode_route(x_x, self.E, ry, mx, self.V)
        self.assertGreater(rt_intact[b], rt_intact[d])
        self.assertGreater(rt_swap[d], rt_swap[b])

    def test_fixtures_and_arm0_native_agreement(self):
        raw = next(base_prefixes(self.V, n=1))
        for cond in (
            "standard",
            "bd_swap",
            "order_reversal",
            "long_gap",
            "both_distant",
            "no_a",
            "a_only_distractors",
        ):
            x_x, x_y, b, d = build_condition_pair(raw, cond)
            self.assertEqual(len(x_x), 128)
            self.assertEqual(len(x_y), 128)
            self.assertNotEqual(b, d)

        # Arm 0 matches native Model.predict()
        x_x, _, _, _ = build_condition_pair(raw, "standard")
        base, reads = self.model.inspect(x_x)
        arm0 = self.model.invention.apply(x_x, base, combine(base, reads, ROUTED))
        np.testing.assert_allclose(arm0, self.model.predict(x_x), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
