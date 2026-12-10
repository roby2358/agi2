import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIRECTORY))
from transfer import Example, induce, read_order_examples


class TransferTests(unittest.TestCase):
    def test_each_source_domain_selects_the_same_program(self):
        examples = read_order_examples(DIRECTORY.parent / "training.txt")
        for domain in ("less", "earlier"):
            cases = [e for e in examples if e.domain == domain]
            self.assertEqual(len(cases), 400)
            self.assertEqual(induce(cases), ("forward", "forward"))
            reversed_labels = [replace(e, label=not e.label) for e in cases]
            self.assertEqual(induce(reversed_labels), ("backward", "backward"))

    def test_depth_comes_from_examples(self):
        relation = np.diag(np.ones(3, dtype=bool), k=1)
        start = np.array([True, False, False, False])
        for distance in (1, 3):
            sample = Example("probe", relation, start, distance, True)
            self.assertEqual(induce([sample]), ("forward",) * distance)

    def test_inconsistent_examples_are_rejected(self):
        sample = Example("probe", np.array([[False]]), np.array([True]), 0, True)
        with self.assertRaisesRegex(ValueError, "No consistent traversal"):
            induce([sample, replace(sample, label=False)])
