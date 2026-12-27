import unittest
import numpy as np
from frame import prompts, occurrences, coefficients


class Frames(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(
            occurrences([np.array([2, 3]), np.array([4, 2, 3, 4])], [2, 3, 4]), 1
        )

    def test_constant_order_control(self):
        rng = np.random.default_rng(98)
        x = rng.normal(size=(8, 64))
        cue = rng.normal(size=(3, 64))
        for key, a in prompts(x, cue).items():
            b = prompts(x, cue[::-1])[key]
            np.testing.assert_allclose(
                coefficients(a, 7), coefficients(b, 7), atol=1e-12
            )
