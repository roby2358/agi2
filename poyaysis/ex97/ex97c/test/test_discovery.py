import unittest
import numpy as np
from discover import Discovery, averages, MODES
from compare import sample


class TestDiscovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Discovery()

    def test_start(self):
        for mode in MODES:
            self.assertEqual(len(self.d.heads(self.d.prompt("i see the")[:2], mode)), 0)
        self.assertEqual(len(self.d.heads(self.d.prompt("sea sea ,"), "split")), 1)

    def test_average(self):
        x = np.eye(2)
        np.testing.assert_allclose(averages(x, "mean"), [[2**-0.5, 2**-0.5]])
        for mode in ["split", "independent"]:
            q = averages(x, mode)
            self.assertLess(q[0] @ q[1], 0.1)
            np.testing.assert_allclose(q, averages(x[::-1], mode)[::-1])

    def test_no_recent_bonus(self):
        ids = self.d.prompt("the ship and the city,")
        p = np.ones(len(self.d.content)) / len(self.d.content)
        for mode in MODES:
            q = self.d.heads(ids, mode)
            prob = self.d.steer(p, ids, q, mode)
            self.assertAlmostEqual(prob.sum(), 1)
            np.testing.assert_array_equal(prob[ids], p[ids])
            np.testing.assert_array_equal(prob[~self.d.content], p[~self.d.content])

    def test_baseline(self):
        self.assertEqual(
            self.d.write("i see the", "off", 9700, 12)[0],
            sample(self.d.codec, self.d.model, "i see the", 9700, 12),
        )
