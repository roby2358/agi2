import unittest
import numpy as np
from corpus import encode, V
from experience import witness, steer
from lexical import tokenizer, draw, load_head, prompt_read
from coherence import prompts, PATTERNS, roles
from model import load


class ExperienceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load("loop")
        cls.tok = tokenizer()
        cls.head = load_head(cls.tok)

    def test_abstains(self):
        for text in (
            "i remember the sea",
            "the father saw the birds\nthe mother remembers the",
            "the mother heard the birds\nthe mother saw the birds\nthe mother remembers the",
        ):
            self.assertIsNone(witness(encode(self.tok, text), self.model))

    def test_vote_preserves_mask(self):
        p = np.ones(V)
        p[::2] = 0
        p /= p.sum()
        h = encode(self.tok, "the")[-1]
        for event in (0, 1):
            updated = steer(p, self.model, event, h)
            np.testing.assert_array_equal(updated[::2], 0.0)
            self.assertAlmostEqual(updated.sum(), 1.0)
            self.assertGreater(np.abs(updated - p).sum(), 0.0)

    def test_sensory_swaps(self):
        for reverse in (True, False):
            for person in ("mother", "father"):
                for e, text in enumerate(prompts(person, reverse)):
                    ids = encode(self.tok, text)
                    self.assertEqual(prompt_read(ids, self.model, self.head), (None, e))
                    self.assertEqual(
                        prompt_read(ids, self.model, self.head, False), (None, None)
                    )

    def test_signed_roles(self):
        for name, pattern in PATTERNS.items():
            with self.subTest(pattern=name):
                result = roles(self.tok, self.model, self.head, pattern)
                self.assertEqual(result["wrong"], 0)
                self.assertEqual(result["abstain"], 128 if name == "unseen" else 0)

    def test_elimination_and_generation(self):
        ids = encode(self.tok, "the woman gives the song to the boy\nwho gave the song")
        (answer,) = self.tok.encode("woman").ids
        self.assertEqual(
            draw(ids, self.model, self.head, np.random.default_rng(0), 1)[len(ids)],
            answer,
        )
        positive = dict(self.model, role_counts=self.model["role_counts"].copy())
        positive["role_counts"][:, -1] = positive["role_counts"][:, -1].clip(min=0)
        self.assertEqual(prompt_read(ids, positive, self.head), (None, None))

    def test_role_reads_sensory_record(self):
        text = "the child saw the stars\nthe boy heard the birds\nto the child goes the song from the boy\nwho received the song"
        (child,) = self.tok.encode("child").ids
        self.assertEqual(
            prompt_read(encode(self.tok, text), self.model, self.head), (child, 1)
        )

    def test_ambiguous_transfer(self):
        event = "the song goes from the mother to the father\n"
        self.assertEqual(
            prompt_read(
                encode(self.tok, event * 2 + "who gave the song"), self.model, self.head
            ),
            (None, None),
        )

    def test_sparse_histograms(self):
        from scipy.sparse import isspmatrix_csr

        values = self.model["bridge_values"]
        self.assertTrue(isspmatrix_csr(values))
        np.testing.assert_allclose(values.sum(1).A1, 1, atol=1e-6)
        self.assertTrue(np.all(values.data > 0))
