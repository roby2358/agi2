"""Unit tests for ex120a broader occurrence-preserving addressing."""

import unittest

import numpy as np

from run import (
    STATE_FNS,
    WEIGHTS_PATH,
    Model,
    base_prefixes,
    build_condition_pair,
    predict_variant,
)


class TestEx120a(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(WEIGHTS_PATH) as bank:
            cls.m_on = Model(bank, event_weight=0.20)
        cls.V = len(cls.m_on.terms)

    def test_all_addressing_variants_flip_paired_cue_and_normalize(self):
        raw = next(base_prefixes(self.V, n=1))
        x_x, x_y, b, d = build_condition_pair(raw, "standard")
        # Ensure cues x[-18], x[-50] are content words for deterministic content_anchor test
        cids = np.flatnonzero(self.m_on.forward.content_mask)
        x_x[-18] = x_x[-2] = int(cids[0])
        x_y[-50] = x_y[-2] = int(cids[1])
        x_x[-50] = int(cids[1])
        x_y[-18] = int(cids[0])
        for name, fn in STATE_FNS.items():
            px, mx = predict_variant(self.m_on, x_x, fn)
            py, my = predict_variant(self.m_on, x_y, fn)
            self.assertGreater(mx, 0.90, msg=name)
            self.assertGreater(my, 0.90, msg=name)
            self.assertGreater(px[b], px[d], msg=name)
            self.assertGreater(py[d], py[b], msg=name)
            self.assertAlmostEqual(float(px.sum()), 1.0, places=10, msg=name)
            self.assertEqual(px[0], 0.0, msg=name)

    def test_short_prefix_abstention(self):
        for name, fn in STATE_FNS.items():
            for short in ([], [1, 2], [1, 2, 0]):
                r, m, a = fn(self.m_on, short)
                self.assertEqual(m, 0.0, msg=name)
                self.assertEqual(a, 0.0, msg=name)


if __name__ == "__main__":
    unittest.main()
