"""Unit tests for ex119b evidence-based participation gating."""

import unittest

import numpy as np

from run import (
    WEIGHTS_PATH,
    Model,
    apply_gated_event,
    base_prefixes,
    build_condition_pair,
    gate_confidence,
    pass1_state,
    unit_rows,
)


class TestEx119b(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS_PATH) as bank:
            cls.model = Model(bank)
            cls.E = unit_rows(bank["embedding"])
        cls.V = len(cls.model.terms)

    def test_exact_baseline_identity_at_zero_m(self):
        raw = next(base_prefixes(self.V, n=1))
        base, reads = self.model.inspect(raw)
        native = self.model.predict(raw)
        _, fin, w_ev, a = apply_gated_event(
            self.model, raw, base, reads, self.E, np.zeros(self.E.shape[1]), 0.0, 0.50, power=2
        )
        self.assertEqual(w_ev, 0.0)
        self.assertEqual(a, 0.0)
        np.testing.assert_allclose(fin, native, atol=1e-12)

    def test_agreement_drops_on_conflicting_successors(self):
        raw = next(base_prefixes(self.V, n=1))
        x = raw.copy()
        x[-17] = x[-49] = x[-1]
        x[-50] = x[-18]
        x[-2] = x[-18]
        r, m, *_ = pass1_state(x, self.E)
        g0, a0 = gate_confidence(r, m, power=0)
        g2, a2 = gate_confidence(r, m, power=2)
        self.assertGreater(m, 0.99)
        self.assertLess(a2, 0.85)
        self.assertLess(g2, g0)

    def test_distribution_normalization(self):
        raw = next(base_prefixes(self.V, n=1))
        x_x, _, b, d = build_condition_pair(raw, "standard")
        base, reads = self.model.inspect(x_x)
        r, m, *_ = pass1_state(x_x, self.E)
        comb, fin, w_ev, a = apply_gated_event(
            self.model, x_x, base, reads, self.E, r, m, 0.70, power=2
        )
        self.assertAlmostEqual(float(comb.sum()), 1.0, places=10)
        self.assertAlmostEqual(float(fin.sum()), 1.0, places=10)
        self.assertGreater(fin[b], fin[d])


if __name__ == "__main__":
    unittest.main()
