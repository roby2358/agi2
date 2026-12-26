import unittest
from refrain import engine, period, predict, distribution, metrics, np


class Refrain(unittest.TestCase):
    def test_reentry(self):
        self.assertEqual(period([3, 4] * 2), 0)
        self.assertEqual(period([3, 4] * 3), 2)
        self.assertFalse(metrics([3] * 16 + [4])["terminal"])
        self.assertTrue(metrics([3] * 16 + [4] + [3] * 16)["reentry"])
        self.assertEqual(metrics([3] * 16)["reuse"], 0)

    def test_longer_period(self):
        row = metrics(list(range(12)) * 10)
        self.assertFalse(row["terminal"])
        self.assertTrue(row["wide"])

    def test_vote(self):
        e = engine()
        h = e.prompt("the sea")
        for start in (h, [0] + h[1:] * 3):
            for arm, flag in [("future", True), ("off", False)]:
                np.testing.assert_allclose(
                    predict(e, start, arm),
                    distribution(np.array([start]), e.model, flag, True)[0][0, 0],
                    atol=1e-7,
                )
        np.testing.assert_array_equal(predict(e, h, "future"), predict(e, h, "retire"))
        self.assertEqual(predict(e, start, "block")[h[1]], 0)
        self.assertGreater(predict(e, start, "retire")[h[1]], 0)
        self.assertLess(
            predict(e, start, "retire")[h[1]], predict(e, start, "future")[h[1]]
        )
