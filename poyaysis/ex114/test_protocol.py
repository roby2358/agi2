import unittest
import numpy as np
from corpus import split
from study import prepare, fit, candidates, unit, tilt
from explore import adjust


class Protocol(unittest.TestCase):
    def test_groups(self):
        seen = set()
        for rows in split():
            part = set()
            for _, _, poem in rows:
                words = sum(poem, [])
                part.update(tuple(words[j : j + 8]) for j in range(len(words) - 7))
            self.assertFalse(seen & part)
            seen.update(part)

    def test_budget(self):
        rng = np.random.default_rng(114)
        p = rng.dirichlet(np.ones(32), 10)
        r = rng.normal(size=p.shape)
        seen = rng.random(p.shape) < 0.4
        for mask in (None, seen):
            q = adjust(p, r, 0.15, mask)
            np.testing.assert_allclose(q.sum(1), 1)
            np.testing.assert_allclose((q * np.log(q / p)).sum(1), 0.15, atol=0.00002)
            if mask is not None:
                np.testing.assert_allclose((p * mask).sum(1), (q * mask).sum(1))
            else:
                np.testing.assert_allclose(q[0], tilt(p[0], r[0]), atol=0.00001)

    def test_read_only(self):
        train, ind, test, s, t, ids, e, judge = prepare()
        m = fit(train, s)
        before = unit(np.ones((16, e.shape[1])))

        def read(text):
            p, d = candidates(text[:2], before, s, ids, e, m)
            return np.vstack([p, *d.values()])

        np.testing.assert_array_equal(
            read(["the", "sea", "storm"]), read(["the", "sea", "ship"])
        )
