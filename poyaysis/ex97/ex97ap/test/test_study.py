import unittest
import numpy as np

from study import compile_votes, retrieve, line, classify, margins
from corpus import NL


class RelationsTest(unittest.TestCase):
    def test_role_is_independent_of_order(self):
        for rows in ([2, 3], [3, 2]):
            ids = [0]
            for person in rows:
                ids.extend([6, person, person + 10, 6, 9, NL])
            for person in rows:
                self.assertEqual(retrieve(ids + [6, person], [12, 13]), person - 2)

    def test_balanced_and_unseen_contexts(self):
        rows, counts = compile_votes([(0, [6, 7, 8]), (1, [6, 9, 10])])
        self.assertEqual(counts, [1, 1])
        self.assertEqual(set(rows), {6})
        tokens, weight = rows[6]
        np.testing.assert_array_equal(tokens, [7, 9])
        np.testing.assert_allclose(np.exp(weight).mean(0), 1)
        self.assertGreater(margins(rows)[6, 7], 0)
        self.assertLess(margins(rows)[6, 9], 0)

    def test_no_information_is_a_tie(self):
        result = classify({}, [(0, [(6, 7)]), (1, [(6, 9)])])
        self.assertEqual(result["balanced"], 0.5)
        self.assertEqual(line([7, NL, 8]), [7])
