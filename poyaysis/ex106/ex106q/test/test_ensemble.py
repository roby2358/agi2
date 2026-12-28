import json
import unittest
import numpy as np
from ensemble import ARTIFACT, ROOT, induction, follow, predictions


class Reads(unittest.TestCase):
    def test_delayed_and_repeated(self):
        x = np.array([[1, 2, 3, 4, 1, 3, 1, 5]])
        read = induction(x, 2, 6)
        np.testing.assert_allclose(read, [[0, 0, 0.5, 0.5, 0, 0]])
        np.testing.assert_allclose(follow(x, 2, read, False), [[0, 0, 0, 0.5, 0.5, 0]])

    def test_no_future(self):
        x = np.array([[1, 2, 3, 1, 4]])
        np.testing.assert_allclose(induction(x, 2, 5), [[0, 0, 1, 0, 0]])
        np.testing.assert_allclose(induction(np.array([[0, 2, 0]]), 1, 5), 0)

    def test_short_prompts(self):
        with np.load(ARTIFACT) as data:
            model = dict(data)
        for x in (np.array([[0]]), np.array([[2, 1, 2]])):
            for name, p in predictions(model, x, True):
                self.assertAlmostEqual(float(p.sum()), 1.0, msg=name)
                self.assertEqual(p[0, 0], 0)

    def test_baseline(self):
        r = json.loads((ROOT / "results.json").read_text())
        old = json.loads((ROOT.parent / "ex106n/results.json").read_text())
        for metric in ("bits", "top1", "top32"):
            self.assertAlmostEqual(
                r["first"]["all"][metric]["aligned4"]["mean"],
                old["aligned"]["all"][metric]["mean"],
            )
