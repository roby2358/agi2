import unittest
from information import expectation, partition, kl, experiment
import numpy as np


class Information(unittest.TestCase):
    def test_query_specific_values(self):
        q = np.array([[0.3, 0.7], [0.2, 0.8]])
        for p in (np.full_like(q, 0.5), np.array([[0.95, 0.05], [0.1, 0.9]])):
            np.testing.assert_allclose(expectation(p, q), -(p * np.log2(q)).sum(1))
            np.testing.assert_allclose(expectation(p, q) - expectation(p, p), kl(p, q))

    def test_lift(self):
        f, l = partition([0, 0, 1, 1])
        np.testing.assert_allclose(l @ f, np.eye(2))
        np.testing.assert_allclose((f @ l).sum(1), 1.0)

    def test_collapse(self):
        r = experiment()["merges"]
        self.assertLess(r["all"]["path_kl"], 1e-12)
        self.assertGreater(r["all"]["identity"], 1)
        self.assertLess(r["sense"]["sense"], 1e-12)
        self.assertGreater(r["cross"]["sense"], 0.5)
