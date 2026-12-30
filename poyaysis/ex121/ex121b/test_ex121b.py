"""Unit tests for ex121b diagnostic helpers."""

import unittest

import numpy as np
from study import fit_and_eval_linear_probe


class TestEx121b(unittest.TestCase):
    def test_linear_probe_recovers_separable_signal(self):
        rng = np.random.default_rng(0)
        Xtr = np.vstack([rng.normal(-2.0, 0.5, (20, 4)), rng.normal(2.0, 0.5, (20, 4))])
        ytr = np.array([0.0] * 20 + [1.0] * 20)
        Xte = np.vstack([rng.normal(-2.0, 0.5, (10, 4)), rng.normal(2.0, 0.5, (10, 4))])
        yte = np.array([0.0] * 10 + [1.0] * 10)
        acc = fit_and_eval_linear_probe(Xtr, ytr, Xte, yte)
        self.assertGreaterEqual(acc, 0.95)


if __name__ == "__main__":
    unittest.main()
