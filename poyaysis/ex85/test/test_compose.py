import json
import unittest
from pathlib import Path
import torch
from compose import Routes, signed_update, reduced_update


class Composition(unittest.TestCase):
    def test_routes(self):
        g = torch.Generator().manual_seed(85)
        h = torch.randn(2, 5, 65, dtype=torch.double, generator=g)
        w = torch.randn(65, 64, dtype=torch.double, generator=g)
        w[:, 3] = 0
        for limit in (3, 15, 31, 63):
            r = Routes(w, limit)
            torch.testing.assert_close(r(h), h @ (r.codes.double().T * r.scale))

    def test_attention(self):
        g = torch.Generator().manual_seed(86)

        def weights(n):
            return torch.randint(-2, 3, (5, n), generator=g).double() / 4

        heads = [
            (weights(5), weights(5), weights(4), torch.zeros(7, 7)) for _ in range(2)
        ]
        compiled = (torch.eye(5, dtype=torch.double), heads)
        y = torch.randn(3, 7, 4, generator=g, dtype=torch.double)
        torch.testing.assert_close(
            signed_update(y, compiled, 2), reduced_update(y, compiled)
        )

    def test_frozen_controls(self):
        root = Path(__file__).resolve().parents[1]
        common = json.loads((root.parent / "ex80/common.json").read_text())
        for corpus, report in json.loads((root / "results.json").read_text()).items():
            self.assertEqual(report["counts"], common[corpus]["counts"])
            scores = report["scores"]
            for arm, rows in common[corpus]["scores"].items():
                self.assertEqual(rows, scores[arm])
            for arm in ("copy", "decoder", "full"):
                self.assertEqual(
                    scores[arm]["miss"]["local"], scores["signed"]["miss"]["local"]
                )
