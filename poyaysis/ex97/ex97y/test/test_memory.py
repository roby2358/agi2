import unittest
import json
import numpy as np

from construction import Writer, Memory, condition
from construction import BUILD
from model import T, distribution


class TestMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = Writer()
        cls.state = Memory().scan(
            "the mother heard the birds. the father saw the birds.", cls.w
        )

    def test_switch_outside_context(self):
        w = self.w
        text = (
            "the mother heard the birds. the father saw the birds."
            + " the days go by and the years go by." * 20
            + " the mother would remember the"
        )
        self.assertGreater(len(w.encode(text)), T)
        state = Memory().scan(text, w)
        weights, _ = w.read(state)
        self.assertAlmostEqual(weights["mother"], 0.95)
        self.assertAlmostEqual(
            w.read(state.scan("the father would remember the", w))[0]["father"], 0.95
        )
        self.assertFalse(w.read(state.scan("the stranger would remember the", w))[0])
        self.assertFalse(w.read(state.scan("the girl would remember the", w))[0])

    def test_same_actor(self):
        w = self.w
        new = self.state.scan("the mother saw the birds. the mother saw the birds.", w)
        self.assertEqual(len(self.state.events["mother"]), 1)
        self.assertEqual(len(new.events["mother"]), 2)
        _, v = w.read(Memory({"mother": new.events["mother"]}, "mother"))
        np.testing.assert_allclose(
            v, w.topic[[w.codec.ids[a] for a in ("saw", "heard")]].mean(0)
        )

    def test_invariants(self):
        w = self.w
        ids = w.encode("the mother would remember the")
        v, c, shift, _ = w.votes(ids, self.state)
        p = distribution(np.array([ids]), w.model, True, True)[0][0, 0]
        np.testing.assert_allclose(v + c, p, atol=1e-7)
        q = condition(v, shift, w.roles)
        self.assertGreater(abs(q - v).sum(), 0)
        np.testing.assert_array_equal(q[w.roles >= 8], v[w.roles >= 8])
        np.testing.assert_allclose(np.bincount(w.roles, weights=q - v), 0, atol=1e-13)
        np.testing.assert_allclose(w.predict(ids, self.state), q + c)
        self.assertAlmostEqual((q + c).sum(), 1)
        self.assertEqual(q[0], 0)
        self.assertGreaterEqual(w.roles[w.codec.ids[","]], 8)
        self.assertGreaterEqual(w.roles[w.codec.ids["the"]], 8)

    def test_registry(self):
        reg = json.loads((BUILD / "registry.json").read_text())
        self.assertEqual(len(reg), 6)
        self.assertEqual(
            reg["8-frequency"]["sizes"], np.bincount(self.w.roles)[:8].tolist()
        )
        for row in reg.values():
            for prior in ("frequency", "equal"):
                self.assertTrue(0 <= row[prior]["mean_tv"] <= 1)
                for key, value in row[prior].items():
                    self.assertGreaterEqual(value, 0)

    def test_draw(self):
        def replay():
            return self.w.draw(
                "i see the sea", self.state, np.random.default_rng(97), 8
            )

        self.assertEqual(replay(), replay())
        with self.assertRaises(ValueError):
            self.w.encode("zzzzzz")
