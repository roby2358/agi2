import unittest
import numpy as np
from head_trials import prepare, rank_metrics, BANDS


class HeadTrials(unittest.TestCase):
    def test_alignment(self):
        heads = np.random.default_rng(1).normal(size=(4, 30, 30))
        x = np.arange(24).reshape(1, -1)
        bank = prepare(dict(heads=heads, terms=np.arange(30)), x)
        expected = np.mean(
            [h[x[0, -hi : 25 - lo]].mean(0) for h, (lo, hi) in zip(heads, BANDS)],
            axis=0,
        )
        np.testing.assert_allclose(bank["base"][0], expected, atol=1e-12)

    def test_no_leak(self):
        logits = np.array([[99.0, 3.0, 3.0, 2.0]])
        metrics = rank_metrics(logits, np.array([2]), np.zeros(4, bool))
        self.assertEqual(metrics["top1"][0], 0.5)
        self.assertAlmostEqual(metrics["bits"][0], np.log2(2 + np.exp(-1)))

    def test_cohort(self):
        from head_trials import ROOT, STUDIES
        import json

        common = None
        for name in STUDIES:
            data = json.loads((ROOT / name / "results.json").read_text())
            if common is None:
                common = data["baseline"]
            self.assertEqual(data["baseline"], common)
            self.assertGreater(len(data), 1)
            for v in data.values():
                self.assertEqual(v["all"]["n"], 4000)
                self.assertEqual(v["new_content"]["n"], 1063)
                self.assertLessEqual(
                    v["all"]["top1"]["mean"], v["all"]["top32"]["mean"]
                )
