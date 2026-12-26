import unittest
from bridge import Whitman, compile_maps, split, replace, SEM, np


class Bridge(unittest.TestCase):
    def test_locality_and_scale(self):
        e = Whitman()
        arms, count = compile_maps(e, split()[0][:10])
        self.assertGreater(count, 0)
        for w in arms.values():
            np.testing.assert_allclose(w @ w.T, np.eye(24), atol=1e-10)
            model = replace(e.model, w)
            delta = model["0"] - e.model["0"]
            delta[2, 1, SEM, :] = 0
            self.assertFalse(delta.any())
        np.testing.assert_array_equal(replace(e.model, arms["D"])["0"], e.model["0"])
        self.assertFalse(np.allclose(arms["future"], arms["shuffle"]))
