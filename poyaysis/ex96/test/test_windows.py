import ctypes as c
import unittest
import torch
from experiment import GRID, EQUAL, select, windows, inputs, tables
from precision import ranked


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m, train, g = inputs()
        cls.ids = train[:3, :32]
        cls.data = tables(cls.m, g)

    def test_limits(self):
        f = c.CDLL("build/partial.so").window_size
        f.argtypes = [c.c_int] * 3
        for width in range(1, 256):
            for share in range(9):
                a, b = [f(width, share, h) for h in (0, 1)]
                self.assertEqual(a + b, 2 * (width // 4))
                self.assertEqual(a, f(width, 8 - share, 1))
                self.assertLessEqual(abs(a - share * (width // 4) / 4), 0.5)

    def test_equal_is_ex95(self):
        zero = (
            -1,
            torch.zeros(4, 512, dtype=torch.double),
            torch.zeros(2, 16, dtype=torch.double),
        )
        p, w, _ = ranked(self.ids, zero, True)
        q, x, _ = windows(self.ids, EQUAL)
        torch.testing.assert_close(p, q, atol=0, rtol=0)
        torch.testing.assert_close(w, x, atol=0, rtol=0)

    def test_dense_grid(self):
        (s, ds), (v, dv) = self.data
        u, d, vh = torch.linalg.svd(dv, full_matrices=False)
        approx = v + (u[:, :, :8] * d[:, None, :8]) @ vh[:, :8]
        ids = self.ids
        n = ids.shape[1]
        idx = torch.arange(n)
        lag = idx[:, None] - idx
        length = idx[:, None] + 1
        q, k = ids[:, :, None], ids[:, None, :]

        def limit(width, share):
            base = width // 4
            return base + (1 if share > 4 else -1) * ((base * abs(share - 4) + 1) // 4)

        for address, retrieval in GRID + [(3, 5), (5, 3)]:
            expected = 0
            for h in range(2):
                keys = limit(2 * length - 1, 8 - address if h else address)
                values = limit(length, 8 - retrieval if h else retrieval)
                i = 2 * h
                a = s[i + 1][q, k] + ds[i + 1][q, k] * (2 * lag < keys)
                prev = k[:, :, :-1]
                a[:, :, 1:] += s[i][q, prev] + ds[i][q, prev] * (
                    2 * lag[:, 1:] + 1 < keys
                )
                a += self.m.W[f"position.{h}"][:n, :n]
                a = a.masked_fill(lag < 0, -torch.inf).softmax(-1)
                recent = a * (lag < values)
                expected = (
                    expected
                    + recent @ (v[h] + dv[h])[ids]
                    + (a - recent) @ approx[h][ids]
                )
            _, actual, _ = windows(ids, (address, retrieval))
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)

    def test_causal(self):
        for cell in [(0, 4), (3, 1)]:
            p, _, _ = windows(self.ids, cell)
            q, _, _ = windows(self.ids[:, :17], cell)
            torch.testing.assert_close(p[:, :17], q)
        with self.assertRaises(ValueError):
            windows(self.ids, (9, 2))

    def test_selection(self):
        self.assertEqual(select(dict.fromkeys(GRID, 1), GRID), EQUAL)
