"""Compare continuous training batches against a single attention pass."""
import unittest

import numpy as np
import torch

from tensors import attend, continuous


class ContinuousTest(unittest.TestCase):
    def test_boundaries(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(42)
        x = torch.from_numpy(rng.normal(size=(32, 64)))
        u = torch.from_numpy(rng.normal(size=(64, 12)))
        for n in (255, 256, 257, 513, 531):
            ids = rng.integers(32, size=n)
            expected = attend(x, u, torch.from_numpy(ids)[None])
            for full in (False, True):
                chunks = list(continuous(ids, x, u, 1, full))
                for i, value in enumerate(expected):
                    actual = torch.cat([chunk[i] for chunk in chunks])
                    torch.testing.assert_close(actual, value[0, :n if full else n-1])
                if not full:
                    targets = torch.cat([chunk[2] for chunk in chunks])
                    torch.testing.assert_close(targets, torch.from_numpy(ids[1:]))


if __name__ == "__main__":
    unittest.main()
