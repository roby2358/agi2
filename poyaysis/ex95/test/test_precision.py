import ctypes as c
import torch
import unittest
from precision import inputs, tables, programs, ranked, pack, V
from measure import budget, priorities, binary_priorities


class Precision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        m, train, group = inputs()
        cls.ids = train[:4, :20].contiguous()
        data = tables(m, group)
        cls.maps = programs(train, data, group)
        cls.binary = binary_priorities(train, *priorities(train, data))
        cls.labels = torch.tensor(group["labels"])

    def test_bitstream(self):
        f = c.CDLL("build/partial.so").unpack_code
        f.argtypes = [c.c_void_p, c.c_int, c.c_int]
        for bits in range(1, 5):
            x = torch.arange(103) % 2**bits
            p = pack(x, bits)
            self.assertEqual(p.numel(), (103 * bits + 7) // 8)
            self.assertEqual(
                [f(p.data_ptr(), i, bits) for i in range(len(x))], x.tolist()
            )

    def test_old_endpoints(self):
        for key, old in [("bit1", self.binary), ("full", self.maps["full"][1:])]:
            p, w, _ = budget(self.ids, old, 25, 25)
            q, x, _ = ranked(self.ids, self.maps[key], False)
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            torch.testing.assert_close(w, x, rtol=0, atol=0)

    def test_group_addressing(self):
        g = self.labels
        index = 2 * (16 * g[:, None] + g[None, :]) + torch.eye(V, dtype=torch.long)
        for key in ("groupError", "magnitude"):
            _, s, v = self.maps[key]
            p, _, _ = budget(self.ids, (s[:, index], v[:, g]), 25, 25)
            q, _, _ = ranked(self.ids, self.maps[key], False)
            torch.testing.assert_close(p, q, rtol=0, atol=0)

    def test_recent_ties(self):
        a, _, _ = ranked(self.ids, self.maps["constant"], False)
        b, _, _ = ranked(self.ids, self.maps["constant"], True)
        self.assertFalse(torch.equal(a, b))
        prefix, _, _ = ranked(self.ids[:, :12], self.maps["constant"], True)
        torch.testing.assert_close(b[:, :12], prefix)

    def test_storage(self):
        for i in range(1, 5):
            _, s, v = self.maps[f"bit{i}"]
            self.assertEqual((s.nbytes + v.nbytes) * 8, (4 * V * V + 2 * V) * i)

    def test_recent_quarter_without_ranking(self):
        # Compute the branch directly from lag and visible length at all 64 widths.
        m, _, g = inputs()
        (s, ds), (v, dv) = tables(m, g)
        u, d, vh = torch.linalg.svd(dv, full_matrices=False)
        grouped = v + (u[:, :, :8] * d[:, None, :8]) @ vh[:, :8]
        ids = torch.arange(V).reshape(6, 64)
        ids[0] = ids[0] % 4
        idx = torch.arange(64)
        lag = idx[:, None] - idx
        length = idx[:, None] + 1
        slots = (2 * length - 1) // 4
        q = ids[:, :, None]
        source = ids[:, None, :]
        expected = 0
        for h in range(2):
            l = 2 * h
            a = s[l + 1][q, source] + ds[l + 1][q, source] * (2 * lag < slots)
            prev = source[:, :, :-1]
            a[:, :, 1:] += s[l][q, prev] + ds[l][q, prev] * (2 * lag[:, 1:] + 1 < slots)
            a += m.W[f"position.{h}"][:64, :64]
            a = a.masked_fill(lag < 0, -torch.inf).softmax(-1)
            recent = a * (lag < length // 4)
            expected = (
                expected + recent @ (v[h] + dv[h])[ids] + (a - recent) @ grouped[h][ids]
            )
        _, actual, _ = ranked(ids, self.maps["constant"], True)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=0)
