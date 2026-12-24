import unittest

import numpy as np

from compose import compose, fit, gates, lookup, schedule


class Composition(unittest.TestCase):
    def test_reveal(self):
        rng = np.random.default_rng(8090)
        a = np.tril(rng.random((8, 12, 12)))
        a /= a.sum(2, keepdims=True)
        v = rng.normal(size=(8, 12, 16))
        for lag in (0, 1, 5, 11):
            suffix = np.triu(a, -lag)
            suffix /= suffix.sum(2, keepdims=True)
            np.testing.assert_allclose(compose(v, gates(a), lag), suffix @ v, atol=1e-12)

    def test_causal(self):
        rng = np.random.default_rng(8091)
        ids = rng.integers(0, 10, (20, 12))
        a = np.tril(rng.random((20, 12, 12)))
        a /= a.sum(2, keepdims=True)
        table, rules = fit(ids, a, rng.normal(size=(20, 12, 8)))

        def run(tokens):
            g, _ = schedule(tokens, rules, "byte")
            return compose(lookup(tokens, table), g, 11)

        changed = ids.copy()
        changed[:, 6:] = 100
        np.testing.assert_array_equal(run(ids)[:, :6], run(changed)[:, :6])
