import unittest
import numpy as np
from scipy.special import softmax
from heads import (
    BANDS,
    correspondence,
    transform,
    flatten,
    histogram,
    band_counts,
    shared,
    factor,
    scores,
    generate,
)


class Heads(unittest.TestCase):
    def test_boundaries_and_unknown_positions(self):
        flat = flatten([np.array([1, 0, 2]), np.array([3, 1])])
        c = histogram(flat, 4, 1)
        self.assertEqual(c.sum(), 3)
        self.assertEqual(c[2, 3], 0)
        self.assertEqual(c[1, 0], 1)
        self.assertEqual(histogram(flat, 4, 2)[1, 2], 1)

    def test_equal_lag_mass(self):
        flat = flatten([np.array([1, 2, 3, 4])])
        first, combined = band_counts(flat, 5, [(1, 1), (1, 2)])
        np.testing.assert_allclose(first[1], histogram(flat, 5, 1))
        _, c, totals = combined
        self.assertEqual(totals, [3, 2])
        self.assertAlmostEqual(c[1, 2] + c[2, 3] + c[3, 4], c[1, 3] + c[2, 4])
        self.assertAlmostEqual(c.sum(), 5)

    def test_compilation(self):
        rng = np.random.default_rng(1)
        targets = [
            softmax(rng.normal(size=(40, 3)) @ rng.normal(size=(3, 40)), axis=1)
            for _ in range(4)
        ]
        m = np.hstack([x for a in targets for x in factor(a, 3)])
        e, w = shared(m, 24)
        for s, a in zip(scores(e, w), targets):
            np.testing.assert_allclose(softmax(s, axis=1), a, atol=1e-12)

    def test_correspondence(self):
        head = np.log([[0.8, 0.2], [0.2, 0.8]])
        np.testing.assert_allclose(
            transform(head, [0, 0, 1], np.mean), np.array([3, 2]) / np.sqrt(13)
        )
        uniform = np.zeros_like(head)
        values = correspondence([head, uniform, uniform, head], [0], [1], np.mean)
        np.testing.assert_allclose(values, [8 / 17, 1, 1, 8 / 17])

    def test_max_pooling(self):
        head = np.log([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3], [0.2, 0.1, 0.7]])
        expected = np.array([8, 5, 3]) / np.sqrt(98)
        for tokens in ([0, 1], [1, 0, 0]):
            np.testing.assert_allclose(transform(head, tokens, np.max), expected)
        np.testing.assert_allclose(
            correspondence([head], [0, 1], [1, 0, 0], np.max), [1]
        )

    def test_lag_alignment(self):
        h = [np.zeros((100, 100)) for _ in range(4)]
        self.assertEqual(BANDS, ((1, 1), (1, 5), (6, 16), (1, 64)))
        for index, (lo, hi) in enumerate(BANDS):
            head = h[index]
            head[1, index + 80] = 1e6
            for lag in (lo, hi):
                prompt = [1] + [2] * (lag - 1)
                self.assertEqual(generate(h, prompt, 1, 106), [index + 80])
            for lag in (lo - 1, hi + 1):
                if lag > 0:
                    prompt = [1] + [2] * (lag - 1)
                    self.assertNotEqual(generate(h, prompt, 1, 106), [index + 80])
            head[1, index + 80] = 0
