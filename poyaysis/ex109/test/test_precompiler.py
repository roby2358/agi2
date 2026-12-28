import unittest

import numpy as np

from ex109.writer import (
    contexts,
    precompile,
    reference,
    write,
)


class CompilerTests(unittest.TestCase):
    def test_boundaries(self):
        x = contexts([np.array([1, 2, 0, 4]), np.array([3])])
        self.assertEqual(x[-1].tolist(), [3, 0, 0, 0, 0, 0])
        self.assertEqual(x[-2].tolist(), [4, 0, 2, 1, 0, 0])

    def test_normalization_and_abstention(self):
        keys = np.zeros((2, 3, 4))
        keys[0, 1, 2] = np.log(3)
        mask = np.array([[True, True, False], [False, False, False]])
        weights = precompile().attend(keys, mask)
        np.testing.assert_allclose(weights[0, :, 2], [0.25, 0.75, 0])
        np.testing.assert_allclose(weights[0, :, 0], [0.5, 0.5, 0])
        self.assertFalse(weights[1].any())

    def test_leave_one_out(self):
        row = np.arange(1, 7)
        self.assertFalse(reference([row] * 8)["supported"].any())
        self.assertTrue(reference([row] * 9)["supported"][-1])

    def test_only_training_neighbors_supply_stability_and_shift(self):
        rows = [np.array([1, 2, 3, 4, 5, 6])] * 9
        a = reference(rows)
        b = reference(rows[:-1] + [np.array([1, 2, 3, 4, 5, 7])])
        for key in ("stable", "shift"):
            np.testing.assert_array_equal(a[key][-1], b[key][-1])

    def test_one_hot_write(self):
        rows = [np.array([1, 2, 3]), np.array([3])]
        bank = {
            "embedding": np.zeros((4, 256)),
            "bands": np.zeros((256, 512)),
            "terms": np.arange(4),
        }
        tables = write(bank, reference(rows), rows)
        expected = np.zeros((4, 4))
        expected[1, 2] = 1
        expected[1, 3] = expected[2, 3] = 0.5
        for matrix in tables:
            np.testing.assert_allclose(matrix, expected)
