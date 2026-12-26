import unittest
from values import (
    Daughter,
    torch,
    maps,
    run,
    contrast,
    PAIRS,
    stimuli,
    CUE,
    READ,
    midpoint,
)


class Values(unittest.TestCase):
    def test_forward(self):
        m = Daughter.load("../ex76")
        pair = PAIRS[0]
        s = stimuli(m, 8)[:, 0].copy()
        s[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        ids = torch.tensor(s.reshape(-1, 22))
        cache = {}
        exact = m.forward(ids, cache)
        z = run(m, ids, maps(m), [], {}, cache)
        a = contrast(m, exact[:, READ], pair)
        b = contrast(m, z, pair)
        self.assertLess(abs(a - b).max(), 1e-11)

    def test_pair_average(self):
        x = torch.randn(6, 128, dtype=torch.double)
        y = midpoint(x)
        torch.testing.assert_close(y[::2], y[1::2])
        torch.testing.assert_close((x - y)[::2], -(x - y)[1::2])
