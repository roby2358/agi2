import unittest
import numpy as np
from joint import channels, combine, codec, e, ARMS, repeats, unit
from model import distribution


class Joint(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(98)
        n = len(codec.labels)
        self.maps = dict(
            topic=unit(rng.normal(size=(n, 24))),
            role=unit(rng.normal(size=(n, 24))),
            project=rng.normal(size=(128, 48)),
            shuffle=np.arange(n),
        )
        self.h = [0] + codec.encode("i hear the birds")
        self.values = channels(self.h, self.maps)

    def test_existing_loop(self):
        p = distribution(np.array([self.h]), e.model, True, True)[0][0, 0]
        np.testing.assert_allclose(
            combine(self.values, self.maps, "base"), p, atol=1e-7
        )

    def test_copy_floor_and_mass(self):
        for arm in ARMS:
            p = combine(self.values, self.maps, arm)
            self.assertAlmostEqual(p.sum(), 1)
            self.assertTrue((p >= self.values[1]).all())
            self.assertEqual(p[0], 0)

    def test_combined_log_odds(self):
        _, copy, t, r = self.values

        def odds(arm):
            x = combine(self.values, self.maps, arm) - copy
            return np.log(x[1] / x[2])

        self.assertAlmostEqual(
            odds("joint") - odds("base"), 2 * (t[1] - t[2] + r[1] - r[2])
        )

    def test_visible_repeat(self):
        self.assertEqual(repeats("to the to the to the".split()), 2)
