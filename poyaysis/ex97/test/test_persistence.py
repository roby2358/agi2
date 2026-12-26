import unittest
import numpy as np
from model import WINDOW, load, forward, poem_state, generation_model, recent_window
from evaluate import evaluation_batches, prior_middle
from corpus import encode, START
from lexical import tokenizer


class MiddleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load("loop")
        cls.tok = tokenizer()

    def test_only_middle_map_changes(self):
        ids = np.array([encode(self.tok, "i remember the sea")])
        _, maps = forward(ids, self.model)
        _, old = forward(ids, prior_middle(self.model))
        for i in (0, 1, 2, 3, 5):
            np.testing.assert_array_equal(maps[i], old[i])
        self.assertGreater(np.max(abs(maps[4] - maps[1])), 1e-4)
        np.testing.assert_allclose(maps[4].sum(-1), 1, atol=1e-6)
        self.assertFalse(np.triu(maps[4], 1).any())

    def test_phrase_uses_first_pass_attention(self):
        ids = np.array(encode(self.tok, "i remember the sea and the wind"))[None, :]
        first = forward(ids, self.model)[1][1][0]
        values = self.model["topics"][ids[0]] * self.model["salience"][ids[0], None]
        state = np.zeros(64)
        actual = poem_state(ids, dict(self.model, anchor_weight=0.0))[0]
        for t in range(len(ids[0])):
            start = max(0, t - 4)
            weights = first[t, start : t + 1]
            state = 0.96 * state + (weights / weights.sum()) @ values[start : t + 1]
            np.testing.assert_allclose(
                actual[t], state / max(1e-8, np.linalg.norm(state)), atol=1e-6
            )

    def test_causal_reset_and_rollover(self):
        traces = []
        suffix = encode(self.tok, " the wind" * 160)[1:]
        for prompt in ("i remember the sea", "i hear the birds"):
            ids = encode(self.tok, prompt)
            active = generation_model(self.model, ids)
            full = ids + suffix
            trace = poem_state(np.asarray([full]), active)
            np.testing.assert_allclose(
                trace[:, : len(ids)], poem_state(np.asarray([ids]), active), atol=1e-6
            )
            h, window = recent_window(full, active)
            self.assertEqual(len(h), WINDOW)
            np.testing.assert_array_equal(window["trace"], trace[:, -WINDOW:])
            traces.append(window["trace"][0, -1])
        self.assertGreater(np.linalg.norm(traces[0] - traces[1]), 0.1)
        self.assertNotIn("trace", self.model)
        self.assertNotIn("opening_end", self.model)
        np.testing.assert_array_equal(poem_state(np.array([[START]]), self.model), 0)

    def test_evaluation_carries_state_across_chunks(self):
        seq = np.array(encode(self.tok, "the ocean\n" + "the city " * 300))
        full = poem_state(seq[None, :-1], self.model)[0]
        seen = []
        for _, _, valid, active in evaluation_batches([seq], self.model):
            seen.extend(active["trace"][valid])
        self.assertEqual(len(seen), len(full))
        # The chunks are sorted by length, so compare a permutation invariant.
        np.testing.assert_allclose(
            np.sum(seen, axis=0, dtype=float), full.sum(0, dtype=float), atol=1e-6
        )
