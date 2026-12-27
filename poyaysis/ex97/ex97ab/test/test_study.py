import json
import persistence
from pathlib import Path
import unittest

import numpy as np

from study import compile_writes, factor, summarize, OPENINGS


class Tests(unittest.TestCase):
    def test_factored_energy_and_rank(self):
        rng = np.random.default_rng(97)
        source = rng.normal(size=(45, 8))
        rows = rng.normal(size=(8, 8))
        ref = rng.normal(size=(8, 8))
        a, b, _ = factor(rows, source.T @ source, ref, 4)
        self.assertEqual(a.shape, (8, 4))
        self.assertEqual(b.shape, (4, 8))
        self.assertAlmostEqual(
            np.linalg.norm(source @ a @ b), np.linalg.norm(source @ ref)
        )

    def test_current_predictor_is_discarded(self):
        rng = np.random.default_rng(42)
        d = 64
        gram = np.eye(4 * d)
        cross = rng.normal(size=(4 * d, d))
        model = dict(
            values=rng.normal(size=(3, d, d)),
            out=rng.normal(size=(3, d, d)),
            keys=object(),
        )
        arm, _ = compile_writes(model, gram, cross)
        cross[:d] *= -1
        control, _ = compile_writes(model, gram, cross)
        np.testing.assert_array_equal(arm["values"], control["values"])
        np.testing.assert_array_equal(arm["out"], control["out"])
        self.assertIs(arm["keys"], model["keys"])

    def test_complete_pairs_only(self):
        scores = summarize(
            [
                dict(prompt=OPENINGS[0], margins=dict(baseline=0, treatment=1)),
                dict(prompt=OPENINGS[1], margins=dict(baseline=0, treatment=None)),
            ]
        )
        self.assertEqual(scores["paired"], 1)
        self.assertEqual(scores["prompt_bootstrap"], [1, 1])

    def test_saved_evidence(self):
        here = Path(__file__).resolve().parents[1]
        result = json.loads((here / "results.json").read_text())
        old = json.loads(
            (
                Path(persistence.__file__).with_name("persistence_results.json")
            ).read_text()
        )
        self.assertEqual(result["paired"], len(old["samples"]))
        for row, prior in zip(result["samples"], old["samples"], strict=True):
            self.assertEqual(row["draws"]["baseline"], prior["draws"]["persistent"])
        self.assertAlmostEqual(
            result["held_bits"]["baseline"], old["held_bits"]["persistent"]
        )
        for name, parts in result["by_position"].items():
            cells = [v for key, v in parts.items() if key != "mean"]
            count = sum(c["count"] for c in cells)
            self.assertEqual(count, result["held_count"])
            bits = sum(c["count"] * c["bits"] for c in cells) / count
            self.assertAlmostEqual(bits, result["held_bits"][name])
