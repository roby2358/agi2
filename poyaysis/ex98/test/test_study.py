import unittest
import numpy as np
import study as s


class Recognition(unittest.TestCase):
    def test_identification(self):
        a = s.structural()
        self.assertEqual(a["compatible"], [6, 6, 1])
        self.assertEqual(a["defect"], 0)
        self.assertEqual(
            [r["accepted"] for r in a["examples"]], [True, True, True, False, False]
        )
        self.assertEqual(a["accepted"], 1)
        self.assertEqual(a["one_edit_accepted"], 6)
        self.assertEqual(a["commuting_maps"], 18)
        pairs = a["examples"][:2]
        np.testing.assert_array_equal(
            s.consistent(
                np.array([r["call"] for r in pairs]),
                np.array([r["response"] for r in pairs]),
            ),
            [a["map"]],
        )

    def test_wrong_map_also_commutes(self):
        x = np.eye(4).reshape(2, 2, 4)
        w = s.fit(x, x[:, ::-1])
        row = s.measure(x[0], x[0], w)
        self.assertEqual(row["defect"], 0)
        self.assertGreater(row["swapped"], row["intact"])
        self.assertIsNone(s.cutoff(x @ w, x))
        self.assertEqual(s.cutoff(x, x), 0.5)

    def test_rotation_holds_out_remaining_pairs(self):
        x = np.repeat(np.eye(2)[None], 4, axis=0)
        result = s.rotate(x, x)
        self.assertEqual(result["folds"], 6)
        self.assertEqual(result["totals"]["intact"], 12)
        self.assertEqual(result["totals"]["swapped"], 0)
