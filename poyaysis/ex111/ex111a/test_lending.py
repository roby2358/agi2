import unittest
import numpy as np
from .lending import groups, examples, changes, fold, render, judge
from .audit import distances


class Transfer(unittest.TestCase):
    def test_holdout(self):
        x = examples((0, 1), (1, 2))
        self.assertEqual(x.shape, (1404, 64))
        facts = x.reshape(-1, 8, 8)
        self.assertFalse((facts.sum(2)[:, :2].sum(1) == 2).any())
        items = facts.sum(1)
        self.assertFalse((items[items[:, 0] == 1, 1:3]).any())

    def test_groups(self):
        for paired, rank in [(False, 8), (True, 4)]:
            g = groups((0, 1), paired)
            self.assertTrue((g.sum(1) > 1).all())
            y = changes(examples((0, 1), (1, 2)), g)
            self.assertEqual(np.linalg.matrix_rank(y), rank)
            a, b, c = np.split(y, 3, axis=1)
            np.testing.assert_array_equal(a, -b)
            np.testing.assert_array_equal(b, c)

    def test_individual_information(self):
        for mode, distinct in [("entry", True), ("paired", False)]:
            swap, obj = distances((0, 1), (1, 2), mode)
            self.assertEqual(swap > 1e-9, distinct)
            self.assertLess(obj, 1e-9)

    def test_full_and_output(self):
        scores, _, _ = fold((0, 1), (1, 2), "full", 111)
        for s in scores.values():
            self.assertEqual(s["wrong"] + s["ambiguous"], 0)
        self.assertIsNone(judge(render(0, 1, 0, None)))
        self.assertEqual(judge(render(0, 1, 0, False)), ("Mara", "key", "Lina", False))
