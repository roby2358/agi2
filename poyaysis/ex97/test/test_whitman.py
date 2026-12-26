import unittest
import numpy as np
from tokenizers import Tokenizer
from corpus import BUILD, V, encode, decode, split, poems
from model import distribution, load, T
from compile_model import windows


class Whitman(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer.from_file(str(BUILD / "tokens.json"))

    def test_no_indents_or_editorial_material(self):
        text = """Title
       [long stage
       direction.]
  The MASON
      singing,
       [The speaker]
       A refrain!

Next
  Another line."""
        self.assertEqual(
            list(poems(text)), ["the mason singing,\n\na refrain!", "another line."]
        )
        train, held = split()
        self.assertTrue(set(train).isdisjoint(held))
        for poem in train + held:
            self.assertTrue(all(l == l.strip() for l in poem.splitlines()))
            self.assertNotIn("the centenarian.\ngive me your hand", poem)

    def test_word_ending_ids(self):
        endings = [self.tok.id_to_token(i) for i in range(34, 57)]
        self.assertEqual(endings, [c + "</w>" for c in "etsldygranohwcpkbxmuizf"])

    def test_text(self):
        s = "i hear america singing,\n\nthe mason pass'd."
        self.assertEqual(self.tok.get_vocab_size(), V)
        self.assertEqual(decode(self.tok, encode(self.tok, s)), s)

    def test_count_targets_once(self):
        seq = np.arange(3 * T)
        seen = np.concatenate([y[valid] for _, y, valid in windows([seq])])
        np.testing.assert_array_equal(np.sort(seen), seq[1:])

    def test_causal_loop(self):
        loop = load("loop")
        self.assertEqual(list(loop["route"]), [0, 0])
        self.assertNotIn("1", loop)
        ids = np.array([encode(self.tok, "i see the sea and i see the sky")])
        for copy in [True, False]:
            p, maps = distribution(ids, loop, copy, False)
            np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
            self.assertEqual(len(maps), 4)
            for m in maps:
                self.assertTrue((np.triu(m, 1) == 0).all())
            q, _ = distribution(ids[:, :5], loop, copy, True)
            np.testing.assert_allclose(q[0, 0], p[0, 4], atol=2e-6)


if __name__ == "__main__":
    unittest.main()
