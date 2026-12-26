import json
import unittest
from semantic import (
    ROOT,
    PAIRS,
    CUE,
    READ,
    Daughter,
    paths,
    stimuli,
    measure,
    torch,
    np,
    difference,
)
from descriptor_alignment import rotations, cross


class Semantic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Daughter.load("../ex76")

    def test_readout_matches_checkpoint(self):
        m = self.m
        pair = PAIRS[1]
        grid = stimuli(m, 8)[:, 0].copy()
        grid[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        ids = torch.tensor(grid.reshape(-1, 22))
        target = m.encode(pair[0][1:] + pair[1][1:])
        self.assertFalse(set(ids.flatten().tolist()) & set(target))
        p = m.forward(ids)[:, READ][:, :, target]
        expected = difference(p).reshape(-1, 2, 3).mean(-1).numpy()
        effects = measure(m, ids, pair, {"full": (m.embed, m.unembed, None)})
        np.testing.assert_allclose(effects["full"], expected, atol=1e-12)

    def test_rotations(self):
        m = self.m
        pair = PAIRS[3]
        grid = stimuli(m, 3)[:, 0].copy()
        grid[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        ids = torch.tensor(grid.reshape(-1, 22))
        target = m.encode(pair[0][1:] + pair[1][1:])
        variants = list(rotations(m))
        self.assertEqual(len(variants), 11)
        matrix = cross(m, ids, target, variants)
        for i, j in [(0, 0), (5, 8)]:
            ref = measure(
                m, ids, pair, {"test": (variants[i][0], variants[j][1], None)}
            )
            np.testing.assert_allclose(matrix[:, i, j], ref["test"], atol=1e-12)

    def test_identity_and_ablation(self):
        m = self.m
        for actual, ref in zip(paths(m, m.W["descriptors"]), (m.embed, m.unembed)):
            torch.testing.assert_close(actual, ref)
        for actual, name in zip(
            paths(m, torch.zeros_like(m.W["descriptors"])), ("input", "output")
        ):
            torch.testing.assert_close(actual, m.W[name + ".word"].T)

    def test_ex80_replication(self):
        reference = json.loads((ROOT.parent / "themes.json").read_text())
        current = json.loads((ROOT / "results.json").read_text())
        for i, pair in enumerate(PAIRS):
            key = pair[0][0] + pair[1][0]
            expected = np.array(reference[key]["opening"])[:, 0]
            np.testing.assert_allclose(
                current["effects"]["intact"]["pairs"][i], expected, atol=1e-12
            )
