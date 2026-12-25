import unittest
import torch
from recent import masks


class Recent(unittest.TestCase):
    def test_shift_and_budget(self):
        n = 128
        causal = torch.ones(n, n, dtype=torch.bool).tril()
        k = torch.arange(1, n + 1)
        for recent in (True, False):
            score, value = masks(n, recent, k)
            total = (score[1] & causal).sum(1) + (score[0] & causal.tril(-1)).sum(1)
            torch.testing.assert_close(total, (2 * k - 1) // 4)
            torch.testing.assert_close((value & causal).sum(1), k // 4)

    def test_exports(self):
        torch.set_num_threads(2)
        ids = torch.arange(384).reshape(3, 128)
        for name in ("near", "recent"):
            model = torch.jit.load(f"build/{name}.pt")
            self.assertEqual(len(list(model.block.forward.graph.inputs())), 2)
            for passes in (1, 2, 3):
                p = model(ids, passes)
                torch.testing.assert_close(p[:, :17], model(ids[:, :17], passes))
                torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, :, 0]))
