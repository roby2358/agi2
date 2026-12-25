import ctypes as c
import unittest
import torch
from measure import V, inputs, tables, priorities, budget, run


class Budget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m, train, group = inputs()
        cls.data = tables(cls.m, group)
        cls.error, cls.freq = priorities(train, cls.data)
        cls.ids = train[:3, :16].contiguous()

    def test_selector(self):
        f = c.CDLL("build/partial.so").select_reads
        f.argtypes = [c.c_void_p, c.c_int, c.c_int, c.c_void_p]
        rng = torch.Generator().manual_seed(94003)
        for n in range(1, 256):
            priority = torch.randint(0, 10, (n,), generator=rng).double()
            order = priority.argsort(descending=True, stable=True)
            for pct in (0, 10, 25, 50, 75, 100):
                expected = torch.zeros(n, dtype=torch.uint8)
                expected[order[: n * pct // 100]] = 1
                actual = torch.empty_like(expected)
                count = f(priority.data_ptr(), n, pct, actual.data_ptr())
                self.assertEqual(count, int(expected.sum()))
                self.assertTrue(torch.equal(actual, expected))

    def test_full(self):
        p, w, t = budget(self.ids, self.error, 100, 100)
        q, x, _ = run(self.ids, torch.full((V,), 3, dtype=torch.uint8))
        self.assertEqual(t["scores"], 1)
        self.assertEqual(t["values"], 1)
        torch.testing.assert_close(w, x, rtol=0, atol=1e-11)
        torch.testing.assert_close(p, q, rtol=0, atol=1e-11)

    def test_causal(self):
        p, _, _ = budget(self.ids, self.freq, 25, 25)
        q, _, t = budget(self.ids[:, :3], self.freq, 25, 25)
        torch.testing.assert_close(p[:, :3], q)
        self.assertEqual(t["values"], 0)
        with self.assertRaises(ValueError):
            budget(self.ids, self.error, 101, 25)

    def test_split_key_alignment(self):
        # Independent dense evaluation of each occurrence in the prefix.
        (s, ds), (v, dv) = self.data
        u, d, vh = torch.linalg.svd(dv, full_matrices=False)
        approx = v + (u[:, :, :8] * d[:, None, :8]) @ vh[:, :8]
        ids = self.ids[0]
        _, w, _ = budget(ids[None], self.error, 25, 25)
        for t, q in enumerate(ids.tolist()):
            n = t + 1
            expected = torch.zeros(128, dtype=torch.double)
            for h in range(2):
                pairs = [
                    (2 * h + half, c) for c in ids[:n].tolist() for half in (1, 0)
                ][:-1]
                chosen = sorted(
                    range(len(pairs)),
                    key=lambda j: -float(ds[pairs[j][0], q, pairs[j][1]].abs()),
                )[: len(pairs) // 4]
                scores = self.m.W[f"position.{h}"][t, :n].clone()
                for j, (part, cid) in enumerate(pairs):
                    scores[(j + 1) // 2] += s[part, q, cid] + (
                        ds[part, q, cid] if j in chosen else 0
                    )
                vals = approx[h, ids[:n]].clone()
                top = self.error[1][h, ids[:n]].argsort(descending=True, stable=True)[
                    : n // 4
                ]
                vals[top] = (v + dv)[h, ids[top]]
                expected += scores.softmax(0) @ vals
            torch.testing.assert_close(w[0, t], expected, atol=1e-10, rtol=0)

    def test_packed(self):
        flags = tuple(x > x.median() for x in self.error)
        packed = budget(self.ids, flags, 25, 25)
        dense = budget(self.ids, tuple(x.double() for x in flags), 25, 25)
        for a, b in zip(packed, dense):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
