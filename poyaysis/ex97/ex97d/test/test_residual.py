import unittest
import numpy as np
from residual import Whitman, MODES, SEM
from model import distribution
from direction import controls


class Residual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Whitman()
        cls.ids = cls.engine.prompt("the ship and the sail upon the sea,")

    def test_controls(self):
        e = self.engine
        for ids in ([0], self.ids, self.ids * 18):
            p = distribution(np.array([ids[-128:]]), e.model, True, True)[0][0, 0]
            np.testing.assert_allclose(e.predict(ids, "off")[0], p, rtol=1e-6)
            post = e.steer(p, ids, e.heads(ids, "independent"), "independent")
            np.testing.assert_allclose(e.predict(ids, "post")[0], post, rtol=1e-6)

    def test_gate(self):
        e = self.engine
        ship = e.codec.ids["ship"]
        for ids in [[0], [0, ship, ship, ship, ship]]:
            p, s, _, base = e.predict(ids, "gated")
            self.assertEqual(s["heads"], 0)
            np.testing.assert_array_equal(p, base)
        self.assertGreater(e.predict(self.ids, "gated")[1]["heads"], 0)

    def test_matching(self):
        result = {m: self.engine.predict(self.ids, m) for m in MODES}
        for p, *_ in result.values():
            self.assertAlmostEqual(float(p.sum()), 1, places=5)
            self.assertEqual(p[0], 0)
        self.assertAlmostEqual(
            result["matched"][1]["tv"],
            min(result["gated"][1]["tv"], result["post"][1]["tv"]),
            places=6,
        )

    def test_only_last_semantic_slice_changes(self):
        e = self.engine
        ids, x = e.state(self.ids)
        y = e.adjust(x, e.heads(ids, "independent"))
        outside = y.copy()
        outside[0, -1, SEM] = x[0, -1, SEM]
        np.testing.assert_array_equal(x, outside)
        z = controls(x, y, np.random.default_rng(1), 20)
        np.testing.assert_allclose(
            np.linalg.norm(z, axis=1), np.linalg.norm(y[0, -1, SEM]), rtol=1e-6
        )
