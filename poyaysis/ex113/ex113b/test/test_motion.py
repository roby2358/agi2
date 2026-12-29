import unittest
import numpy as np
from ex113b.motion import current, score


class Motion(unittest.TestCase):
    def test_reversal(self):
        x = np.eye(3)
        y = np.roll(x, 1, axis=0)
        j = current(x, y)
        np.testing.assert_allclose(score(x, y, j), 1)
        np.testing.assert_allclose(score(y, x, j), -1)
        np.testing.assert_allclose(current(y, x) + j, 0)

    def test_fixed_ends(self):
        from ex113b.paths import swap

        x = np.eye(4)
        j = current(x[:-1], x[1:])
        self.assertEqual(swap(x[None], j)[0], 4)
        self.assertEqual(swap(x[[0, 2, 1, 3]][None], j)[0], -4)
