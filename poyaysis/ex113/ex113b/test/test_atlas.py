import unittest
import numpy as np
from ex113b.atlas import contributions, blocks, routes


class Geometry(unittest.TestCase):
    def test_return(self):
        a = np.eye(4)
        np.testing.assert_allclose(contributions(a[[0, 1, 2, 0]][None]), [0, 0, 1, 0])

    def test_redundancy(self):
        np.testing.assert_allclose(
            contributions(np.ones((1, 4, 1))), [1, 0, 0, 0], atol=1e-10
        )

    def test_unknowns(self):
        s = dict(enc=np.array, e=np.eye(2))
        np.testing.assert_allclose(
            blocks([0, 0, 0, 1, 1], s, 2, np.zeros(2)), [[0, 0], [0, 1]]
        )

    def test_routes(self):

        a = np.eye(4)
        x = np.stack([a[[0, 1, 2, i]] for i in range(4)])
        r = routes(x)
        self.assertEqual(r["ties"], 1)
        self.assertEqual(r["routes"]["C"]["share"], 0.25)
        self.assertEqual(r["outside_p25_p50_p75"][1], 0)
