import unittest
import torch
from boundaries import trace


class TestLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.program = torch.jit.load("build/loop.pt")
        cls.ids = torch.arange(384).reshape(3, 128)

    def test_full_vocabulary(self):
        exact, p = trace(self.ids, 0, 0)
        q, states = self.program(self.ids)
        self.assertEqual(len(states), 4)
        for i, h in enumerate(states):
            torch.testing.assert_close(h, exact[:, i], atol=1e-9, rtol=0)
        torch.testing.assert_close(q, p, atol=1e-9, rtol=0)

    def test_causal(self):
        p, _ = self.program(self.ids)
        for n in (1, 9, 64):
            q, _ = self.program(self.ids[:, :n])
            torch.testing.assert_close(p[:, :n], q, atol=1e-10, rtol=0)

    def test_phase(self):
        ids = self.ids[:, :16]
        p, rows = self.program(ids)
        _, four = self.program(ids, 4)
        torch.testing.assert_close(rows[3], four[3])
        _, repeat = self.program(ids, 2, 0, False)
        torch.testing.assert_close(rows[1], repeat[1])
        self.assertFalse(torch.allclose(rows[3], repeat[3]))
        torch.testing.assert_close(p.sum(2), torch.ones_like(p[:, :, 0]))

    def test_reject_invalid(self):
        with self.assertRaises(torch.jit.Error):
            self.program(self.ids, 0)
