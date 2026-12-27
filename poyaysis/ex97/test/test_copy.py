import unittest
import numpy as np
from lexical import tokenizer, load_head, votes, draw
from model import distribution, load
from corpus import encode, START


class CopyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = tokenizer()
        cls.model = load("loop")
        cls.head = load_head(cls.tok)

    def test_separate_channels(self):
        ids = encode(self.tok, "i hear the sea, i hear the wind,")
        legal = self.head.allowed(ids)
        native, _, base, shares = votes(ids, self.model, legal)
        expected = (
            distribution(np.array([ids]), self.model, True, True)[0][0, 0] * legal
        )
        np.testing.assert_allclose(native, expected / expected.sum(), atol=1e-7)
        _, _, mass, new = votes(ids, self.model, legal, "boundary")
        self.assertEqual(mass, base)
        self.assertGreater(new[shares.argmax()], shares.max())
        p, _, reduced, same = votes(ids, self.model, legal, "boundary", 0.25)
        np.testing.assert_array_equal(new, same)
        self.assertAlmostEqual(reduced / (1 - reduced), 0.25 * mass / (1 - mass))
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertFalse(p[~legal].any())

    def test_no_copy(self):
        for ids in [[START], encode(self.tok, "the sea the sea")]:
            legal = self.head.allowed(ids)
            p, _, mass, _ = votes(ids, self.model, legal, "boundary", 0.0)
            self.assertEqual(mass, 0.0)
            ref = (
                distribution(np.array([ids]), self.model, False, True)[0][0, 0] * legal
            )
            np.testing.assert_allclose(p, ref / ref.sum(), atol=1e-7)

    def test_generation(self):
        ids = draw(
            encode(self.tok, "i hear,"),
            self.model,
            self.head,
            np.random.default_rng(97),
            35,
            "boundary",
            0.25,
        )
        self.assertTrue(self.head.values[ids[-1], -1])

    def test_direction_changes_vocabulary_without_changing_copy_share(self):
        from model import vote_logits, copy_share

        ids = np.array([encode(self.tok, "the city and the sea")])
        v, c, _ = vote_logits(ids, self.model, True, True)
        no_direction = dict(self.model, advance=np.zeros_like(self.model["advance"]))
        u, d, _ = vote_logits(ids, no_direction, True, True)
        np.testing.assert_array_equal(c, d)
        self.assertGreater(np.max(abs(u[..., 1:] - v[..., 1:])), 0.001)
        np.testing.assert_allclose(copy_share(u, d, 1), copy_share(v, c, 1), atol=1e-7)
