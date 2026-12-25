import ctypes as c
import unittest

import torch
from common_scores import Simulator
from rank import V, inputs, tables, write
from study import policies, run


class Partial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m, train, cls.group = inputs()
        cls.data = tables(cls.m, cls.group)
        cls.arms = policies(train, cls.data, cls.group)
        cls.ids = torch.arange(V).reshape(6, 64)

    def test_shipped(self):
        # Bind ex80's unchanged batch routine from the very same binary.
        sim = Simulator.__new__(Simulator)
        sim.batch = c.CDLL("build/partial.so").batch
        sim.batch.argtypes = (
            [c.c_int] * 2 + [c.c_void_p] + [c.c_int] * 3 + [c.c_void_p] * 3
        )
        p, _, traffic = run(self.ids, self.arms["shipped"])
        torch.testing.assert_close(p, sim(self.ids, 4)[2], rtol=0, atol=1e-10)
        self.assertFalse(any(traffic.values()))

    def test_independent_dense_writes(self):
        (s, ds), (v, dv) = self.data
        u, sigma, vh = torch.linalg.svd(dv, full_matrices=False)
        approx = v + (u[:, :, :8] * sigma[:, None, :8]) @ vh[:, :8]
        exceptions = torch.zeros(V * V, dtype=torch.bool)
        exceptions[self.group["pairs"]] = True
        for name in ("split32", "address", "value", "exact0"):
            roles = self.arms[name]
            a = (roles & 1).bool()
            pairs = a[:, None] | a[None, :] | exceptions.view(V, V)
            expected = write(
                self.m,
                self.ids,
                [(s, ds), (approx, v + dv - approx)],
                [pairs, roles >> 1],
            )
            torch.testing.assert_close(
                run(self.ids, roles)[1], expected, rtol=0, atol=1e-10
            )

    def test_budget_and_causality(self):
        roles = self.arms["split32"]
        for bit in (1, 2):
            self.assertEqual(int((roles & bit).count_nonzero()), 32)
        p, _, _ = run(self.ids, roles)
        prefix, _, _ = run(self.ids[:, :17], roles)
        torch.testing.assert_close(p[:, :17], prefix)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            run(torch.tensor([[V]]), self.arms["split32"])
