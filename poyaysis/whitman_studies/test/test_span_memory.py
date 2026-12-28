import unittest
from types import SimpleNamespace

import numpy as np

from experiments.span_memory.memory import DECAY, SPAN, Memory


class Writes(unittest.TestCase):
    def setUp(self):
        matrix = np.zeros((4, 4))
        self.model = SimpleNamespace(
            invention=SimpleNamespace(topic=matrix), lags=[matrix] * 4
        )
        bank = {
            "embedding": np.eye(4),
            "bands": np.eye(4),
            "lag": np.zeros((4, 2, 4, 2)),
        }
        self.mem = Memory(self.model, bank)

    def test_read_before_write(self):
        m = self.mem
        m.write(1)
        m.write(2)
        state = m.state.copy()
        np.testing.assert_allclose(m.read(1)[:, 2], 1)
        np.testing.assert_equal(m.state, state)
        m.write(0)
        np.testing.assert_allclose(m.state, state * DECAY)
        m.reset()
        self.assertFalse(m.history)
        self.assertFalse(m.state.any())

    def test_span_and_unknown(self):
        m = self.mem
        m.write(1)
        m.write(0)
        m.write(2)
        np.testing.assert_allclose(m.state[:, 2, 1], [0, 1, 1])
        for _ in range(SPAN):
            m.write(0)
        self.assertFalse(m.attention(3).any())

    def test_address(self):
        m = self.mem
        m.write(1)
        m.write(2)
        self.model.invention.topic[1, 3] = np.log(3) / 2
        np.testing.assert_allclose(m.attention(3), [[1, 0], [0.5, 0.5], [0.25, 0.75]])
