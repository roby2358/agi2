import unittest

import numpy as np

from fields import normalize, scores, shift
from schema import clamp, torch, variation


class Fields(unittest.TestCase):
    def test_clamped(self):
        a = torch.tensor([[1, 2, 3], [4, 5, 6]])
        ids = clamp(a, torch.tensor([[8, 8, 8], [9, 9, 9]]), {-1, -3})
        self.assertEqual(ids.tolist(), [[1, 8, 3], [1, 9, 3], [4, 8, 6], [4, 9, 6]])
        self.assertEqual(variation(ids[:, 2:].numpy(), 2), 0)
        self.assertEqual(variation(ids[:, 1:2].numpy(), 2), 0.25)

    def test_compilation(self):
        rng = np.random.default_rng(44)
        ids = rng.integers(0, 384, (3, 8))
        q, k = rng.normal(size=(2, 3, 385, 128))

        def expand(parts):
            return sum(u[shift(ids, d)] for d, u in enumerate(parts))

        x = expand(k)
        x[:, 1:, :64] = x[:, :-1, :64].copy()
        x[:, 0, :64] = 0
        p = rng.normal(size=(8, 8))
        direct = expand(q) @ x.transpose(0, 2, 1) + p
        np.testing.assert_allclose(scores(q, k, ids, p), direct, atol=1e-12)
        a = normalize(direct)
        np.testing.assert_allclose(a.sum(2), 1)
        np.testing.assert_array_equal(np.triu(a, 1), 0)
