import unittest
import torch
from compiler import order
from loop import rms


class Structural(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.net = torch.jit.load("build/structural.pt")
        cls.ids = torch.arange(384).reshape(3, 128)

    def test_structure(self):
        block = self.net.block
        self.assertEqual(
            set(self.net.w), {"embed", "readout", "pointer", "bias", "position"}
        )
        self.assertEqual(
            set(dict(block.named_buffers())),
            {"recognize", "express", "forms", "values", "position"},
        )
        self.assertEqual(len(list(block.forward.graph.inputs())), 2)
        self.assertEqual(tuple(block.recognize.shape), (128, 128))
        self.assertEqual(tuple(block.express.shape), (128, 128))

    def test_unroll(self):
        x = self.net.w["embed"][self.ids]
        for n in (1, 2, 3):
            x = self.net.block(x)
            p = self.net(self.ids, n)
            torch.testing.assert_close(p, self.net.decode(self.ids, x))
            torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, :, 0]))
            torch.testing.assert_close(p[:, :17], self.net(self.ids[:, :17], n))

    def test_shared_values(self):
        from compiler import original_values
        from shared import advance
        from address import raw
        from shared import mix

        old = torch.jit.load("../ex88/build/loop.pt")
        x = old.w["embed"][self.ids]
        for phase in (0, 1):
            a = mix(raw(old.w, x, self.ids, phase), old.w["position"])
            mid, y = advance(old.w, self.ids, x, a, phase)
            v = original_values(old.w, x, self.ids, phase)
            torch.testing.assert_close(x + (a @ v).sum(1), mid)
            x = y

    def test_order(self):
        x = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 3.0, 0.0], [2.0, 6.0, 1.0]], dtype=torch.double
        )
        self.assertEqual(order(x), [1, 2, 0])
