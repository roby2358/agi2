import unittest
import numpy as np
from lexical import language, load_head, tokenizer
from corpus import START, V, encode, decode, words
from measure import check
from model import load
from lexical import draw


class HeadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        cls.head = load_head(cls.tok)
        cls.seqs, cls.legal = language(cls.tok)

    def test_all_prefixes(self):
        result = check(self.head, self.legal)
        self.assertEqual(result["errors"], 0)
        self.assertLess(result["max_state_error"], 1e-8)

    def test_every_binary_pattern(self):
        n = len(self.head.attention)
        planes = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        recent = np.where(planes, V - 1, START)
        expected = self.head.values[recent].reshape(len(recent), -1)
        np.testing.assert_allclose(self.head.features(recent), expected, atol=1e-9)

    def test_history_invariance(self):
        rng = np.random.default_rng(98)
        n = len(self.head.attention)
        prefixes = list(self.legal)
        ends = np.flatnonzero(self.head.values[:, -1])
        for i in range(0, len(prefixes), 128):
            batch = prefixes[i : i + 128]
            recent = rng.integers(0, V, size=(len(batch), n))
            for row, p in zip(recent, batch):
                row[: len(p)] = p[::-1]
                row[len(p)] = rng.choice(ends)
            states = self.head.detect(recent)
            states[np.arange(len(batch)), i + np.arange(len(batch))] -= 1
            self.assertLess(np.max(np.abs(states)), 1e-8)

    def test_invalid_prefix(self):
        token = next(p[0] for p in self.legal if len(p) == 1)
        with self.assertRaises(ValueError):
            self.head.allowed([token] * len(self.head.attention))

    def test_generation(self):
        lexicon = {decode(self.tok, s) for s in self.seqs}
        ids = draw(
            encode(self.tok, "i see"),
            load("loop"),
            self.head,
            np.random.default_rng(9700),
            128,
        )
        self.assertTrue(self.head.values[ids[-1], -1])
        self.assertTrue(set(words(decode(self.tok, ids))) <= lexicon)


if __name__ == "__main__":
    unittest.main()
