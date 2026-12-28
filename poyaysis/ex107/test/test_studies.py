import json
import unittest
import numpy as np
from bank import alternatives
from studies import ROOT, compare, STUDIES
from ex107k.study import longest


class Controls(unittest.TestCase):
    def test_swap_control(self):
        x = np.arange(72).reshape(3, 24)
        y = np.array([[1] * 12, [1, 2] * 6, [0] * 12])
        alt, valid = alternatives(x, y, np.hstack([x, y]))
        np.testing.assert_array_equal(valid, [True, True, False])
        np.testing.assert_array_equal(alt[:2], y[[1, 0]])
        row = compare(np.zeros((3, 7)), valid)
        self.assertEqual(row["samefirst"]["n"], 2)
        self.assertEqual(row["samefirst"]["rate"], 0.5)

    def test_copy(self):
        np.testing.assert_array_equal(
            longest(np.array([[1, 2, 3, 4]]), np.array([[2, 3, 5]])), [2]
        )

    def test_reference(self):
        old = json.loads((ROOT / "results.json").read_text())
        for study in STUDIES:
            metrics = json.loads((ROOT / study / "results.json").read_text())["metrics"]
            for row in metrics.values():
                self.assertEqual(row["later"]["n"], 6612)
                self.assertEqual(row["samefirst"]["n"], 6042)
            if study == "ex107k":
                for new, key in [
                    ("join_all", "join_all"),
                    ("broad", "mean4"),
                    ("immediate", "join1"),
                ]:
                    self.assertEqual(
                        [v["rate"] for v in metrics[new].values()][:4],
                        old["metrics"][key]["rate"],
                    )

    def test_fixed_boundary(self):
        info = json.loads((ROOT / "stress.json").read_text())
        self.assertEqual(info["same_two"], 3050)
        self.assertEqual(info["swap_pairs"], 518)
        for row in info["studies"]["ex107d"]["saved_bits"].values():
            self.assertEqual(row["rate"], 0.5)
            self.assertEqual(row["se"], 0)
