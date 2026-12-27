import unittest

import numpy as np

from study import top_credit


class CreditTest(unittest.TestCase):
    def test_tied_and_unique_winners(self):
        x = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 0]])
        credit, ties = top_credit(x, np.array([1, 0, 0]))
        np.testing.assert_array_equal(credit, [0.5, 0, 1])
        np.testing.assert_array_equal(ties, [True, True, False])

    def test_tie_credit_invariant_to_column_order(self):
        x = np.array([[0.1, 0.4, 0.4]])
        first, _ = top_credit(x, np.array([1]))
        second, _ = top_credit(x[:, [2, 0, 1]], np.array([2]))
        np.testing.assert_array_equal(first, second)
