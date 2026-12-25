import unittest

import numpy as np

from packed import decode
from relations import fit_pairs, tie_routes
from routes import PATTERNS, dictionary, encode_blocks, shared, shuffled


class Routes(unittest.TestCase):
    def test_signed_blocks(self):
        block = np.array([[1, 0, 2, -3], [0, -1, 0, 2]], dtype="i1")
        examples = np.tile(np.vstack([block, -block]), (8, 1))
        book = dictionary(examples, 2)
        blob = encode_blocks(examples, book)
        np.testing.assert_array_equal(decode(blob, 4, 2), examples)
        self.assertEqual(len(blob), 3 + len(examples) * 2 // 8)

    def test_nearest(self):
        rng = np.random.default_rng(82)
        for width, count in PATTERNS:
            rows = rng.integers(-3, 4, size=(1024, width))
            book = dictionary(rows, count)
            blob = encode_blocks(rows, book)
            chosen = decode(blob, width, count)
            options = np.vstack([book, -book])
            expected = ((rows[:, None] - options) ** 2).sum(-1).min(1)
            np.testing.assert_array_equal(((rows - chosen) ** 2).sum(1), expected)

    def test_signed_sum(self):
        x = np.tile([-1, 1, 0, 1], 32)
        matrix = np.outer(x, x[::-1])
        array = np.stack([matrix, -matrix, 2 * matrix, 0 * matrix])
        _, bits, recovered = next(shared(array, (1,)))
        self.assertEqual(bits, 2176)
        np.testing.assert_array_equal(recovered, array)

    def test_pair_recovery(self):
        a = np.eye(16)
        matrix = np.column_stack([a, -a])
        left, right, sign = fit_pairs(matrix).T
        np.testing.assert_array_equal(matrix[:, left] * sign, matrix[:, right])
        self.assertEqual(len(set(left) | set(right)), 32)

    def test_shuffle(self):
        codes = np.arange(128).reshape(4, 4, 8)
        other = shuffled(codes, 81)
        np.testing.assert_array_equal(np.sort(other, axis=-1), codes)
        self.assertFalse(np.array_equal(codes, other))

    def test_paired_opposites(self):
        rng = np.random.default_rng(10)
        a = rng.integers(-3, 4, size=(4, 128, 64), dtype=np.int8)
        codes = np.concatenate([a, -a], axis=2)
        np.testing.assert_array_equal(tie_routes(codes, False), codes)
        self.assertFalse(np.array_equal(tie_routes(codes, True), codes))
