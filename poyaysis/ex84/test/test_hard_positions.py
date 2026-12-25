import json
import unittest
from pathlib import Path

from hard_positions import expand, subsets, torch


class HardPositions(unittest.TestCase):
    def test_restore(self):
        rng = torch.Generator().manual_seed(84)
        x = torch.randn(4, 7, 16, dtype=torch.float64, generator=rng)
        q = torch.linalg.qr(torch.randn(16, 16, dtype=x.dtype, generator=rng)).Q
        mean = x.mean((0, 1))
        for k in (3, 16):
            u = q[:, :k]
            y = x @ u
            restored = expand(y, u, mean)
            torch.testing.assert_close(restored @ u, y)
            torch.testing.assert_close(
                (restored - mean) @ q[:, k:], torch.zeros_like(x[:, :, k:])
            )
            if k == 16:
                torch.testing.assert_close(restored, x)

    def test_masks(self):
        a = torch.tensor([[[1, 0], [1, 0], [1, 0], [1, 0]]])
        b = a.clone()
        c = a.clone()
        b[:, 1:3] = b[:, 1:3].flip(2)
        c[:, 2:] = c[:, 2:].flip(2)
        masks = subsets(a, b, c)
        self.assertEqual(masks["both"].tolist(), [[False, False, True, False]])
        self.assertEqual(masks["miss"].tolist(), [[False, True, True, False]])
        self.assertTrue(torch.equal(~masks["hit"], masks["miss"]))

    def test_reference_and_partition(self):
        review = json.loads(Path("../ex80/floor.json").read_text())
        for corpus, data in json.loads(Path("hard.json").read_text()).items():
            counts = data["counts"]
            self.assertEqual(counts["hit"] + counts["miss"], counts["all"])
            for arm, source in [
                ("cut", "no_second_layer_heads"),
                ("table", "last_two"),
            ]:
                self.assertAlmostEqual(
                    data[arm]["all"]["top"], review[corpus][source]["agreement"][0]
                )
                self.assertAlmostEqual(
                    data[arm]["all"]["tv"], review[corpus][source]["tv"]
                )
                self.assertEqual(data[arm]["both"]["top"], 0)
            for key in ("state64", "family21", "state21", "write21"):
                for metric in ("top", "tv"):
                    average = (
                        sum(counts[k] * data[key][k][metric] for k in ("hit", "miss"))
                        / counts["all"]
                    )
                    self.assertAlmostEqual(average, data[key]["all"][metric])

    def test_position_only(self):
        from hard_positions import position_only, reduced_update

        y = torch.eye(3, dtype=torch.float64)[None]
        w = torch.eye(4, dtype=y.dtype)
        pos = torch.zeros(3, 3, dtype=y.dtype)
        head = (w, w, w[:, :3], pos)
        norm, heads = position_only((w, [head]))
        result = reduced_update(y, (norm, heads))
        torch.testing.assert_close(result[0, 2], result[0, 0, 0].expand(3) / 3)
        self.assertTrue(torch.equal(head[0], w))
