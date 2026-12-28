import unittest
import numpy as np
from experiment import (
    evidence,
    pairs,
    margins,
    association,
    factor,
    material,
    tokenize,
    split,
)


class Consequences(unittest.TestCase):
    def test_changes(self):
        # Two histories with the same middle token, different futures.
        seqs = [np.array([1, 2, 3]), np.array([4, 2, 5]), np.array([1, 2, 3])]
        edge, views = evidence(seqs, 6)
        self.assertEqual(edge[3, 4], 0)
        self.assertEqual(edge.sum(), 6)
        for k in ("fixed", "change"):
            np.testing.assert_allclose(views[k].sum(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(
            views["change"].toarray()[2] - views["fixed"].toarray()[2],
            [0, 0, -1, 2 / 3, 0, 1 / 3],
            atol=1e-12,
        )

    def test_pairing(self):
        rows = [np.array([1, 2, 3, 4, 5, 6, 7, 8, i]) for i in range(9, 19)]
        data = pairs(rows, 100, False)
        self.assertEqual(len(data), 5)
        np.testing.assert_array_equal(data[:, :, 7], 8)
        self.assertEqual(len(pairs(rows, 100, True)), 0)

    def test_cancel(self):
        a, b = np.random.default_rng(3).normal(size=(2, 10, 2, 64))
        np.testing.assert_allclose(margins(a, b), margins(a + a[:, :1], b))

    def test_reference(self):
        _, vocab, seqs = tokenize(split()[0])
        matrix = association(seqs, 2049)
        emb, captured = factor([matrix])
        self.assertTrue(0 < captured[0] < 1)
        self.assertEqual(emb.shape, (2049, 64))
        result = material(emb, vocab, "dirt")
        self.assertEqual(result["mapped_pairs"], 25)
        self.assertEqual(result["held"]["median_rank"], 39)
