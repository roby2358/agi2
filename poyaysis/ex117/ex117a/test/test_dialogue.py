from itertools import islice
import unittest
import numpy as np
from dialogue import Chat, Model, segments, words, GAIN, BUDGET, SPAN
from dialogue import raw_stories, TRAIN
from study import f1, lexical, supported
from bridge import Stream, relations


class Conversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model(
            [
                segments('"Where is it?" she asked. “Over there!” "Oh."'),
                segments('"I see it." "What?" "An apple!"'),
            ],
            True,
        )

    def test_role_swap_changes_reading(self):
        stories = [segments("Lily helped Ben. Ben saw Lily. Lily saw Ben. Ben smiled.")]
        a, b = words("Lily helped Ben."), words("Ben helped Lily.")
        old = Model(stories, False)
        new = Model(stories, True)
        np.testing.assert_allclose(old.observe(a), old.observe(b), atol=1e-9)
        self.assertGreater(np.linalg.norm(new.observe(a) - new.observe(b)), 1e-5)

    def test_relation_direction_and_boundaries(self):
        first, second, *_ = relations(
            [["a", "b", "c"], ["d", "e"]], dict(zip("abcde", range(5)))
        )
        self.assertTrue(supported(first, 0, 1))
        self.assertFalse(supported(first, 1, 0))
        self.assertTrue(supported(second, 0, 2))
        self.assertFalse(supported(first, 2, 3))

    def test_full_story_and_boundaries(self):
        for text in [
            '"Hello." she said. “Hi!” More',
            "Rain fell. It stopped!",
            "No punctuation",
        ]:
            self.assertEqual([w for row in segments(text) for w in row], words(text))
        self.assertEqual(
            segments("Rain fell. It stopped!"),
            [["rain", "fell", "."], ["it", "stopped", "!"]],
        )
        self.assertEqual(len(self.model.keys), 5)

    def test_training_stream_keeps_every_token(self):
        for story in islice(raw_stories(), TRAIN):
            self.assertEqual([w for row in segments(story) for w in row], words(story))

    def test_free_text_and_history(self):
        chat = Chat(self.model)
        for line in [
            "Lily has an apple. What could Lily do?",
            "π ???",
            "🌀",
            "Sure!",
            "it",
        ]:
            best, drafts = chat.reply(line)
            self.assertTrue(best.row)
            self.assertTrue(all(np.isfinite(d.error) for d in drafts))
            self.assertLessEqual(len(chat.history), 5)
            np.testing.assert_allclose(chat.history[-1], self.model.observe(best.row))
        self.assertEqual(words("A. B?"), ["a", ".", "b", "?"])

    def test_continuous_window(self):
        # Only the first story supplies a link from a to b, 64 places apart.
        index = dict(zip("abc", range(3)))
        story = [["a"] + ["c"] * 63, ["b"]]
        stream = Stream([story, [["a"] + ["c"] * 99]], index, np.eye(3))
        tail = ["?"] * 63
        self.assertGreater(stream.prediction(["a"] + tail)[1], 0.0)
        np.testing.assert_allclose(stream.prediction(["a"] + tail + ["?"]), 0.0)
        self.assertEqual(stream.sources[0][1, 0], 0.0)

    def test_only_committed_tokens_survive(self):
        chat = Chat(self.model)
        history = []
        for line in ["Where is it?", "I see it."] * 5:
            best, _ = chat.reply(line)
            history += words(line) + best.row
            self.assertEqual(chat.tokens, history[-64:])

    def test_first_draft_identical(self):
        m = self.model
        turns = [m.observe(words("Where is it?"))]
        aim = m.project(m.context(turns), np.arange(len(m.keys)))
        draws = np.random.default_rng(42).random((BUDGET, SPAN))
        best, drafts = m.run(turns, aim, draws, GAIN, 0.0, [], m.stream.prediction)
        fresh = m.run(turns, aim, draws, 0.0, 0.0, [], m.stream.prediction)[1]
        self.assertEqual(drafts[0], fresh[0])
        self.assertEqual(best.error, min(d.error for d in drafts))
        measured = m.context(turns + [m.observe(best.row)])
        self.assertAlmostEqual(
            best.error, np.linalg.norm(measured - m.context(turns + [aim]))
        )

    def test_echo_is_not_new(self):
        prefix = lexical(words("I see a boat."))
        self.assertEqual(f1(prefix - prefix, {"river"}), 0)
