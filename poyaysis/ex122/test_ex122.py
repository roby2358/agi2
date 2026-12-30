"""Unit tests for ex122 centered contrasts and abstention logic."""

import unittest

import numpy as np
from study import select_with_abstention


class TestEx122(unittest.TestCase):
    def test_abstention_on_tie_and_selection_on_margin(self):
        sel, pi, ent = select_with_abstention({"lily": 0.1, "ben": 0.1}, beta=10.0, ent_thresh=0.95)
        self.assertIsNone(sel)
        self.assertAlmostEqual(ent, 1.0, places=5)

        sel2, pi2, ent2 = select_with_abstention({"lily": 0.8, "ben": 0.1}, beta=10.0, ent_thresh=0.95)
        self.assertEqual(sel2, "lily")
        self.assertLess(ent2, 0.5)


if __name__ == "__main__":
    unittest.main()
