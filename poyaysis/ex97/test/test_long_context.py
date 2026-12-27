"""Directed counts and how they reach causal attention."""

import unittest
import numpy as np
from compile_model import add_pairs, pair_factors, pair_scores, PAIR_RULE
from model import (
    PAIR_LIMIT,
    WINDOW,
    load,
    pair_attention,
    relation_maps,
    relation_queries,
)
from corpus import START, NL


class PairTest(unittest.TestCase):
    def test_unit_weight_across_lines_and_lags(self):
        seq = [START, 2, 3, NL, 4, 5, 6, 7]
        counts = np.zeros((10, 10), int)
        add_pairs(counts, [seq, [START, 8, 9]], PAIR_LIMIT)
        self.assertEqual(counts[2, 3], 1)
        self.assertEqual(counts[2, 7], 1)
        self.assertEqual(counts[7, 2], 0)
        self.assertEqual(counts[7, 8], 0)
        self.assertEqual(counts[2, NL], 1)
        self.assertEqual(counts.sum(), 22)
        add_pairs(counts, [seq], PAIR_LIMIT)
        self.assertEqual(counts[2, 7], 2)

    def test_256_included_257_excluded(self):
        seq = [START, 2] + [3] * 255 + [4, 5]
        counts = np.zeros((6, 6), int)
        add_pairs(counts, [seq], PAIR_LIMIT)
        self.assertEqual(counts[2, 4], 1)
        self.assertEqual(counts[2, 5], 0)

    def test_attention_uses_past_to_present_direction(self):
        counts = np.zeros((6, 6), int)
        counts[2, 4], counts[3, 4], counts[4, 3] = 8, 2, 100
        q, k = pair_factors(counts, 6, "raw")
        ids = np.array([[START, 2, 3, 2, 4]])
        a = pair_attention(ids, q[ids], k)[0]
        # log1p followed by softmax gives relative weights 9, 3, 9.
        np.testing.assert_allclose(a[-1], [0, 9 / 21, 3 / 21, 9 / 21, 0], atol=1e-6)
        self.assertFalse(np.triu(a).any())
        self.assertFalse(a[:2].any())

    def test_signed_and_positive_smoothing(self):
        counts = np.array([[0, 0, 0], [0, 9, 1], [0, 1, 9]])
        actual = pair_scores(counts, "signed")
        self.assertAlmostEqual(actual[1, 1], np.log(10 / 6))
        self.assertAlmostEqual(actual[1, 2], np.log(2 / 6))
        np.testing.assert_allclose(actual[0], 0.0)
        np.testing.assert_allclose(
            pair_scores(counts, "positive"), np.maximum(actual, 0)
        )
        np.testing.assert_allclose(pair_scores(np.zeros_like(counts), "signed"), 0.0)
        np.testing.assert_allclose(
            pair_scores(np.outer([0, 1, 3], [0, 2, 6]), "signed"), 0.0
        )

    def test_rare_association_outranks_common_pair(self):
        counts = np.array([[0, 0, 0], [0, 90, 910], [0, 9, 1]])
        q, k = pair_factors(counts, 3, "signed")
        ids = np.array([[1, 2, 1]])
        a = pair_attention(ids, q[ids], k)[0, -1]
        expected = counts.sum(1) * counts[:, 1].sum() / counts.sum()
        ratio = (1 + counts[1:, 1]) / (1 + expected[1:])
        np.testing.assert_allclose(a[:2], ratio / ratio.sum(), atol=1e-6)
        self.assertGreater(a[1], a[0])

    def test_maps_causal_across_line(self):
        model = load("loop")
        ids = np.arange(2, 2 + WINDOW)[None]
        ids[0, -4] = NL
        q = relation_queries(ids, model)
        maps = relation_maps(ids, model, q)
        self.assertEqual(str(model["pair_rule"]), PAIR_RULE)
        self.assertEqual(len(maps), 2)
        self.assertGreater(maps[1][0, -1, 0], 0)
        for a in maps:
            np.testing.assert_allclose(a[0, 1:].sum(-1), 1, atol=1e-6)
            self.assertFalse(np.triu(a, 1).any())
        np.testing.assert_allclose(
            q[:2, :, -1], relation_queries(ids[:, -3:], model)[:2, :, -1]
        )
        np.testing.assert_allclose(
            q[1, :, -1], relation_queries(ids[:, -1:], model)[1, :, -1]
        )
