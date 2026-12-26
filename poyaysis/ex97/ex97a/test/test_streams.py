import unittest
import numpy as np

from streams import ARMS, LIMIT, cut, load, segments, split, words
from compare import LINE, model_for, sample, token_view
from model import distribution


class Streams(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.held = split()
        cls.codecs = {name: load(name) for name in ARMS}

    def test_round_trip(self):
        for key in "AC":
            codec = self.codecs[key]
            for s in self.train + self.held:
                self.assertEqual(codec.decode(codec.encode(s)), s)
            self.assertTrue(any("\n" in s and len(s) > 1 for s in codec.labels))
            self.assertIn("on the ", codec.labels)

    def test_cut_never_bridges_missing_word(self):
        self.assertEqual(list(cut("the glass sea", {"the", "sea"})), ["the", "sea"])
        b = self.codecs["B"]
        self.assertEqual(
            [b.decode(ids) for ids in segments(b, "the zzzzzz sea")], ["the", "sea"]
        )
        with self.assertRaises(ValueError):
            b.encode("the zzzzzz sea")

    def test_whole_tokens(self):
        a, b = self.codecs["A"], self.codecs["B"]
        lexicon = {w for s in self.train for w in words(s)}
        self.assertLessEqual(set(b.labels[1:]), {s.strip(" ") for s in a.labels})
        self.assertTrue(all(set(words(s)) <= lexicon for s in b.labels[1:]))
        self.assertIn("i see the", token_view(b, LINE))
        self.assertEqual(
            b.decode(b.encode("i see the moon,\nthe sea.")), "i see the moon,\nthe sea."
        )

    def test_model_shapes_and_causality(self):
        for name, codec in self.codecs.items():
            m = model_for(name)
            self.assertLessEqual(len(codec.labels), LIMIT)
            self.assertEqual(m["embed"].shape, (len(codec.labels), 128))
            self.assertEqual(list(m["route"]), [0, 0])
            ids = np.array([[0] + codec.encode("i see the moon, the sea.")])
            p, _ = distribution(ids, m, True, False)
            q, _ = distribution(ids[:, :3], m, True, True)
            np.testing.assert_allclose(p[:, 2], q[:, 0], atol=2e-6)
            np.testing.assert_allclose(p.sum(-1), 1, atol=2e-6)

    def test_generation(self):
        b = self.codecs["B"]
        s = sample(b, model_for("B"), "i see", 9700, 128)
        self.assertLessEqual(set(words(s)), {w for p in self.train for w in words(p)})

    def test_backfill(self):
        from collections import Counter

        b, d = self.codecs["B"], self.codecs["D"]
        self.assertEqual(d.labels[: len(b.labels)], b.labels)
        self.assertEqual(len(set(d.labels)), LIMIT)
        counts = Counter(w for s in self.train for w in words(s))
        self.assertLessEqual(
            max(counts[w] for w in counts if w not in d.ids),
            min(counts[w] for w in d.labels[len(b.labels) :]),
        )
        self.assertEqual(d.decode(d.encode(LINE)), LINE)

    def test_shared_readout(self):
        d, e, f = map(model_for, "DEF")
        for key in d.keys() - {"read"}:
            np.testing.assert_array_equal(d[key], e[key])
            np.testing.assert_array_equal(d[key], f[key])
        expected = d["embed"][:, 80:104].T / np.sqrt(24)
        np.testing.assert_allclose((e["read"] - d["read"])[80:104], expected, atol=1e-6)
        shuffled = (f["read"] - d["read"])[80:104]
        self.assertFalse(np.allclose(shuffled, expected))
        np.testing.assert_allclose(np.sort(shuffled), np.sort(expected), atol=1e-6)

    def test_cue_contexts(self):
        from themes import PAIRS, contexts

        d = self.codecs["D"]
        base = contexts(d, self.held)
        excluded = {w for pair in PAIRS for g in pair for w in g.split()}
        self.assertEqual(base.shape, (96, 18))
        for row in base:
            self.assertTrue(excluded.isdisjoint(words(d.decode(row))))
