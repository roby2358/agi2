"""Unit tests for ex121 fixtures, retention invariants, and trajectory reader."""

import unittest

from fixtures import build_fixtures
from reader import evaluate_trajectory


class TestEx121(unittest.TestCase):
    def test_fixture_counterbalancing(self):
        fixtures = build_fixtures(max_pairs=4)
        self.assertEqual(len(fixtures), 4 * 2 * 2 * 2)
        dir_fx = [f for f in fixtures if not f.transfer]
        ind_fx = [f for f in fixtures if f.transfer]
        self.assertEqual(len(dir_fx), len(ind_fx))
        # Indirect resolution must not name the object (token-level check)
        for f in ind_fx:
            self.assertNotIn(f.obj_a, f.events["A_sat"].split())
            self.assertNotIn(f.obj_b, f.events["B_sat"].split())
        # Candidates must be length-matched
        for f in fixtures:
            self.assertEqual(len(f.cand_a.split()), len(f.cand_b.split()))

    def test_trajectory_reader_convergence_vs_drift_vs_loop(self):
        # Productive resolution followed by disengagement is NOT drift
        resolved_toks = (
            ["ben", "looked", "for", "his", "kite", "by", "the", "tree"]
            + ["ben", "found", "his", "kite", "in", "the", "tall", "grass"]
            + ["the", "sun", "shone", "brightly", "over", "the", "warm", "hill"] * 6
        )
        m_res = evaluate_trajectory(resolved_toks, "ben", "kite", "lily", "boat")
        self.assertEqual(m_res.resolved, 1.0)
        self.assertEqual(m_res.drifted, 0.0)
        self.assertGreaterEqual(m_res.p_t, 2.0)

        # Unresolved with no engagement in final 24 tokens IS drift
        drift_toks = (
            ["ben", "sat", "on", "the", "grass", "for", "a", "while"]
            + ["the", "sun", "shone", "brightly", "over", "the", "warm", "hill"] * 7
        )
        m_drift = evaluate_trajectory(drift_toks, "ben", "kite", "lily", "boat")
        self.assertEqual(m_drift.resolved, 0.0)
        self.assertEqual(m_drift.drifted, 1.0)

        # Repeated 4-grams trigger loop_rate > 0
        loop_toks = ["ben", "looked", "for", "his", "kite", "and", "he", "sighed"] * 8
        m_loop = evaluate_trajectory(loop_toks, "ben", "kite", "lily", "boat")
        self.assertGreater(m_loop.loop_rate, 0.5)


if __name__ == "__main__":
    unittest.main()
