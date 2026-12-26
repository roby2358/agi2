import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ex97g"))
from soundings import V, content, solve, recurrent, confirm, dev, bootstrap, phrase


class Solver(unittest.TestCase):
    def setUp(self):
        self.p = np.ones(V) / V
        self.x, self.y = np.flatnonzero(content)[:2]
        self.a = np.zeros((self.x + 1, V))
        self.a[self.x, self.y] = 1

    def test_abstain(self):
        np.testing.assert_array_equal(solve(self.p, [0], self.a), self.p)

    def test_mass_and_odds(self):
        q = solve(self.p, [self.x], self.a, 4)
        self.assertAlmostEqual(q.sum(), 1)
        np.testing.assert_array_equal(q[~content], self.p[~content])
        self.assertAlmostEqual(q[self.y] / q[self.x], np.exp(4))
        np.testing.assert_allclose(q, recurrent(self.p, [self.x, self.x], self.a))

    def test_panels(self):
        self.assertFalse(set(dev) & set(confirm))
        self.assertEqual(bootstrap({1: [[2], [2]], 2: [[2]]})["limits"], [[2, 2]])

    def test_phrase_mass(self):
        self.assertAlmostEqual(phrase(self.p, [self.x, self.y]).sum(), 1)
