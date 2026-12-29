import unittest
import numpy as np
from study import tilt, steer, prior, E, state


class TestStudy(unittest.TestCase):
    def test_budget(self):
        p = prior.copy()
        p[0] = 0
        p /= p.sum()
        seen = np.arange(len(p)) < 17
        q = tilt(p, seen, np.linspace(-3, 3, len(p)))
        self.assertEqual(q[0], 0)
        self.assertAlmostEqual(q[seen].sum(), p[seen].sum())
        self.assertAlmostEqual(q.sum(), 1)
        self.assertFalse(np.allclose(q, p))

    def test_short(self):
        self.assertIs(steer([1] * 15, prior, None, 0.1, 0), prior)
        np.testing.assert_array_equal(state([0] * 16), np.zeros(E.shape[1]))

    def test_windows(self):
        from ex110k.windows import direction
        from study import normalize

        m = np.random.default_rng(110).normal(size=(len(E.T), len(E)))
        x = np.arange(1, 301)
        anchor = normalize(state(x[:16]) @ m)
        np.testing.assert_allclose(direction(x[:20], "256", m, anchor), anchor)
        for width in (16, 32, 64, 128, 256):
            expected = normalize(state(x[296 - width : 296]) @ m)
            np.testing.assert_allclose(direction(x, str(width), m, anchor), expected)
        np.testing.assert_array_equal(direction(x, "fixed", m, anchor), anchor)
        np.testing.assert_allclose(
            direction(x, "dual", m, anchor),
            (anchor + direction(x, "16", m, anchor)) / 2,
        )

    def test_relay(self):
        from ex110l.relay import Relay, V, update

        m = np.random.default_rng(110).normal(size=(256, len(E)))
        x = np.arange(1, 41)
        for name in ("fast", "protected", "fitted", "protected_fit"):
            d = np.eye(256)
            engine = Relay(x[:16], name, m, d)
            for word in x[16:]:
                y, s = engine.advance(word)
                self.assertEqual(y, word)
            other = Relay(x, name, m, d)
            np.testing.assert_allclose(s, other.s)
            np.testing.assert_allclose(engine.read(), other.read())
            self.assertAlmostEqual(engine.read().sum(), 1)
        initial = V[1]
        s = initial.copy()
        for _ in range(8):
            s = update(s, 2, "fast", None)
        np.testing.assert_allclose(s, (initial + V[2]) / 2, atol=1e-12)

    def test_gate_budget_and_prefix(self):
        from ex110m.rates import Adaptive, NAMES
        from ex110l.relay import V

        m = V.T
        x = np.arange(1, 53)
        for name in (*NAMES, "known_break", "known_reinforce"):
            engine = Adaptive(x, name, m, None)
            prefix = Adaptive(x[:28], name, m, None)
            self.assertEqual(prefix.flags, engine.flags[:12])
            np.testing.assert_allclose(engine.prev, V[x[-8:]].sum(0), atol=1e-12)
            blocks = np.array(engine.flags).reshape(-1, 12)
            np.testing.assert_array_equal(blocks.sum(1), [3, 3, 3])
            np.testing.assert_allclose(
                (2 ** (-np.where(blocks, 3.25, 0.25) / 64)).prod(1), 2 ** (-12 / 64)
            )
