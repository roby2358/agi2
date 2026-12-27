import unittest
import numpy as np
from model import WINDOW, load, forward, poem_state, generation_model, recent_window
from evaluate import evaluation_batches
from model import token_context, input_state, unit
from corpus import encode, START
from lexical import tokenizer


class ContextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load("loop")
        cls.tok = tokenizer()

    def test_context_changes_both_addresses(self):
        from address_check import address_probe

        probe = address_probe(self.tok, self.model)
        for head in ("short", "long"):
            self.assertGreater(probe[head]["query_change"], 1e-6)
            self.assertGreater(probe[head]["key_change"], 1e-6)
            self.assertNotAlmostEqual(*probe[head]["scores"])

    def test_causal_addresses(self):
        ids = np.array([encode(self.tok, "the sea and the wind and the rain")])
        _, full = forward(ids, self.model)
        _, prefix = forward(ids[:, :-1], self.model)
        for i in (2, 3):
            np.testing.assert_allclose(full[i][:, :-1, :-1], prefix[i], atol=1e-6)

    def test_both_maps_change(self):
        ids = np.array([encode(self.tok, "i remember the sea")])
        _, maps = forward(ids, self.model)
        self.assertGreater(np.max(abs(maps[0] - maps[2])), 1e-5)
        self.assertGreater(np.max(abs(maps[3] - maps[1])), 1e-5)
        np.testing.assert_allclose(maps[3].sum(-1)[0, 2:], 1, atol=1e-6)
        self.assertFalse(maps[3][0, :2].any())
        self.assertFalse(np.triu(maps[3], 1).any())

    def test_predecessor_changes_token_in_context(self):
        m = self.model
        a, b = divmod(int(m["codes2"][np.argmax(m["mix2"])]), len(m["embed"]) + 1)
        ids = np.array([[0, b - 1], [a - 1, b - 1]])
        topics = token_context(ids, m)
        state = input_state(ids, m, topics)
        np.testing.assert_array_equal(state[0, 1], m["embed"][b - 1])
        self.assertGreater(np.linalg.norm(state[1, 1] - state[0, 1]), 1e-6)
        np.testing.assert_array_equal(state[0, 1, :80], state[1, 1, :80])

    def test_recent_state_is_token_based(self):
        ids = np.array(encode(self.tok, "i remember the sea and the wind"))[None, :]
        values = token_context(ids, self.model)[0]
        state = np.zeros(64)
        actual = poem_state(ids, dict(self.model, anchor_weight=0.0))[0]
        for t, value in enumerate(values):
            state = 0.96 * state + value
            np.testing.assert_allclose(actual[t], unit(state), atol=1e-6)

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

    def test_late_token_score_excludes_the_opening(self):
        from persistence import OPENINGS, TokenProfiles
        from corpus import split

        profiles = TokenProfiles(split()[0], self.tok)
        self.assertTrue(np.all(np.linalg.norm(profiles.anchors, axis=1) > 0))
        opening = encode(self.tok, OPENINGS[0])
        self.assertIsNone(profiles.margin(opening * 96, 0))


class TransferTest(unittest.TestCase):
    def test_transfer_to_a_new_endpoint(self):
        from model import transfer_votes

        # A->B and C->D are parallel. E is an unrelated alternative.
        space = np.zeros((11, 3), dtype="f")
        space[6:] = [[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1], [1, -1, 1]]
        ids = np.array([[6, 7, 8, 10]])
        attention = np.zeros((1, 4, 4), dtype="f")
        attention[:, :, 0] = 1
        scores = transfer_votes(ids, attention, space)
        self.assertGreater(scores[0, 2, 9], scores[0, 2, 10])
        self.assertFalse(scores[0, :2].any())
        np.testing.assert_allclose(
            scores[:, 2:3],
            transfer_votes(ids[:, :3], attention[:, :3, :3], space, True),
        )
        for replacement in (6, 1):
            ids[0, 2] = replacement
            self.assertFalse(transfer_votes(ids, attention, space)[0, 2].any())

    def test_streamed_transition_gram(self):
        from compile_model import transition_space

        rng = np.random.default_rng(97)
        topics = rng.normal(size=(20, 6))
        poems = [np.array([6, 7, 8, 1, 9, 10]), np.array([11, 12, 13])]
        compressed = transition_space(poems, topics, 2)
        delta = topics[[7, 8, 10, 12, 13]] - topics[[6, 7, 9, 11, 12]]
        axes = np.linalg.svd(delta, full_matrices=False)[2][:2]
        exact = topics @ axes.T
        np.testing.assert_allclose(
            compressed @ compressed.T, exact @ exact.T, atol=1e-6
        )


class BridgeTest(unittest.TestCase):
    def test_destination_selects_middle(self):
        from model import bridge_votes

        # Same left cue, opposite destinations with different bridges.
        m = dict(
            bridge_ptr=np.array([0] * 7 + [2] * 5),
            bridge_right=np.array([7, 8]),
            bridge_values=np.eye(2),
            bridge_prior=np.zeros(2),
            topics=np.zeros((11, 2)),
            advance=np.zeros((11, 2)),
        )
        m["advance"][7:9] = np.eye(2)
        ids = np.array([[6], [6], [0]])
        votes = bridge_votes(
            ids, np.zeros((3, 1, 1)), np.array([[[1, 0]], [[0, 1]], [[1, 0]]]), m
        )
        self.assertEqual(votes[0, 0].argmax(), 0)
        self.assertEqual(votes[1, 0].argmax(), 1)
        self.assertFalse(votes[2].any())

    def test_bridge_is_causal(self):
        from model import bridge_votes, recurrent

        m = load("loop")
        ids = np.array(
            [encode(tokenizer(), "i hear the birds singing and i see the stars")]
        )
        _, maps, trace = recurrent(ids, m)
        full = bridge_votes(ids, maps[3], trace, m)
        prefix = ids[:, :-2]
        _, maps, trace = recurrent(prefix, m)
        last = bridge_votes(prefix, maps[3], trace, m, True)
        np.testing.assert_allclose(last, full[:, -3:-2], atol=1e-6)

    def test_no_triples_across_lines_or_poems(self):
        from compile_model import compile_bridge

        seqs = [np.array([6, 7, 8, 1, 9, 10]), np.array([11, 12, 13])]
        m = compile_bridge(seqs)
        self.assertEqual(m["bridge_right"].tolist(), [8, 13])
        self.assertEqual(m["bridge_ptr"][11], 1)
        self.assertEqual(
            np.asarray(m["bridge_values"].argmax(1)).ravel().tolist(), [7, 12]
        )
