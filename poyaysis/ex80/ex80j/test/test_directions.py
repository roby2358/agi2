import unittest
from directions import ROOT, json, GROUPS, frames, np
from partitions import splits


class Directions(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(len(list(splits())), 35)
        for groups in GROUPS.values():
            self.assertEqual(len(set("".join(groups))), 8)
            half = [s[:2] for s in groups]
            rows = list(frames(half, 802, 1))
            self.assertEqual(len(rows), 32)
            for a, b in zip(rows[::2], rows[1::2]):
                self.assertEqual(a[:-1], b[:-1])
                self.assertNotEqual(a[-1], b[-1])

    def test_reference(self):
        r = json.loads((ROOT / "results.json").read_text())
        i = json.loads((ROOT.parent / "ex80i/results.json").read_text())
        self.assertEqual(len(r["axes"]), 24)
        self.assertEqual(
            [r["axes"][2][k] for k in ["position", "character"]], i["natural"]["flips"]
        )
        for j in (0, 1):
            effects = np.array(r["probes"]["boundary"])[j]
            self.assertGreater(effects[0, 1, 0], 0)
            self.assertLess(effects[1, 1, 0], 0)
