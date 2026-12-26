import unittest
import numpy as np
from transfer import Whitman, SEM, expression, replace, rotations


class Transfer(unittest.TestCase):
    def test_scale_and_scope(self):
        e = Whitman()
        op, _ = rotations(e, ["the ship and the city, the waves and the sea"])
        bridge = expression(e)
        model = replace(e.model, op @ bridge)
        for i in range(2):
            v = model["0"][2, i, SEM]
            original = e.model["0"][2, i, SEM]
            np.testing.assert_allclose(v @ v.T, original @ original.T, atol=1e-7)
        self.assertIs(model["read"], e.model["read"])
        np.testing.assert_array_equal(model["0"][:2], e.model["0"][:2])
