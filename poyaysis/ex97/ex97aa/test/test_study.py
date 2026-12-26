from collections import Counter
import unittest
import numpy as np
from study import basis, block, observations, shuffle, tokenizer, sweep
from corpus import split


class Shared(unittest.TestCase):
    def test_fragments_punctuation_and_lines(self):
        tok = tokenizer(split()[0])
        events = list(observations(["whale,\nwhale"], tok))
        pieces = tok.encode("whale").ids
        self.assertEqual(len(pieces), 2)
        a, b = pieces
        self.assertEqual(events, [((a,), b), ((a, b), tok.token_to_id(",")), ((a,), b)])
        ids, x = block(events, 1, tok.get_vocab_size())
        self.assertAlmostEqual(x[ids[(a,)], b], np.log(3))

    def test_pooled_svd(self):
        events = [(("a", "b"), 0), (("a", "b"), 0), (("b", "a"), 1), (("b", "b"), 2)]
        layers = [block(events, k, 3)[1].toarray() for k in (1, 2)]
        v, scale = basis(sum(x.T @ x for x in layers), 1)
        x = np.vstack(layers)
        x -= x.mean(1, keepdims=True)
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        np.testing.assert_allclose(x @ v @ v.T, (u[:, :1] * s[:1]) @ vt[:1], atol=1e-12)
        np.testing.assert_allclose(scale**2, s[:1])

    def test_nested_ranks_match_independent_heads(self):
        x = np.random.default_rng(97).normal(size=(25, 12))
        g = x.T @ x
        for rank, v, scale in sweep(g, (2, 4, 8)):
            direct, d = basis(g, rank)
            np.testing.assert_allclose(v @ v.T, direct @ direct.T, atol=1e-12)
            np.testing.assert_allclose(
                (v * scale**2) @ v.T, (direct * d**2) @ direct.T, atol=1e-12
            )

    def test_shuffle(self):
        events = [((str(i), "the"), i) for i in range(16)] + [(("the",), 42)]
        result = shuffle(events, 970)
        self.assertNotEqual(events, result)

        def counts(rows):
            return Counter((len(c), c[-1], t) for c, t in rows)

        self.assertEqual(counts(events), counts(result))
