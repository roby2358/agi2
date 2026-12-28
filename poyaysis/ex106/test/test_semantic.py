import unittest
import numpy as np
from scipy.special import softmax
from semantic import incidence, counts, compile_head, logits, stream, unseen_trials


class Semantic(unittest.TestCase):
    def test_order_and_duplicate_invariance(self):
        lookup = np.array([-1, 0, 1, 2])
        a = incidence([np.array([1, 2, 1, 0]), np.array([3, 2])], lookup, 3)
        b = incidence([np.array([2, 1]), np.array([2, 3])], lookup, 3)
        np.testing.assert_array_equal(counts(a), counts(b))
        np.testing.assert_array_equal(counts(a).diagonal(), [1, 2, 1])

    def test_low_rank_shared_space(self):
        x = np.random.default_rng(106).normal(size=(40, 4))
        x -= x.mean(0)
        a = softmax(x @ x.T, axis=1)
        recovered = softmax(logits(*compile_head(a, 4)), axis=1)
        np.testing.assert_allclose(recovered, a, atol=1e-10)

    def test_unseen_intruder(self):
        docs = incidence([np.array([0, 1, 2])], np.arange(6), 6)
        a, b, c, d = unseen_trials(docs, np.eye(6))[0]
        self.assertEqual({a, b, c}, {0, 1, 2})
        self.assertGreaterEqual(d, 3)

    def test_stream(self):
        x = np.random.default_rng(4).normal(size=(40, 40))
        words = stream(x, [1, 2], 12, 106)
        self.assertEqual(words, stream(x, [2, 1], 12, 106))
        self.assertEqual(len(set(words + [1, 2])), 14)
