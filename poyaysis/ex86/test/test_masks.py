import json
from pathlib import Path
import unittest
import torch
from rank import inputs, tables, write, downstream, attention, gates, BUDGET, V
from examine import Engine, cases, mask


class Ranking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model, ids, group = inputs()
        cls.ids = ids[:3]
        cls.data = tables(cls.model, group)
        cls.masks = json.loads(Path("masks.json").read_text())

    def test_budget(self):
        for selection in self.masks.values():
            for items, n, k in zip(selection, (V * V, V), BUDGET):
                self.assertEqual(len(items), k)
                self.assertEqual(int(mask(items, n).sum()), k)
                self.assertTrue(all(0 <= idx < n for idx in items))

    def test_exact_endpoint(self):
        m = self.model
        a = write(m, self.ids, self.data, gates(1))
        torch.testing.assert_close(a, attention(m, m.embed[self.ids], 0))
        torch.testing.assert_close(
            downstream(m, self.ids, a), m.forward(self.ids).exp()
        )

    def test_gradient(self):
        g = gates(0.25)

        def loss(g):
            a = write(self.model, self.ids, self.data, g)
            return downstream(self.model, self.ids, a).square().sum()

        grads = torch.autograd.grad(loss(g), g)
        for i, grad in enumerate(grads):
            idx = grad.abs().argmax()
            values = []
            for delta in (1e-5, -1e-5):
                trial = [v.detach().clone() for v in g]
                trial[i].view(-1)[idx] += delta
                values.append(float(loss(trial)))
            self.assertAlmostEqual(
                (values[0] - values[1]) / 2e-5, float(grad.flatten()[idx]), places=6
            )

    def test_c_matches_first_write(self):
        engine = Engine()
        for selection in cases(self.masks).values():
            g = [mask(selection[0], V * V).reshape(V, V), mask(selection[1], V)]
            expected = self.model.embed[self.ids] + write(
                self.model, self.ids, self.data, g
            )
            actual, _ = engine.run(self.ids, selection)
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
        _, a = engine.run(self.ids, [None, None])
        _, b = engine.run(self.ids, self.masks["shipped"], 1)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
