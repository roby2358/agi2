import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from markov import END, START, Markov, detokenize, tokenize_text


class MarkovTests(unittest.TestCase):
    def test_mdl_credit_assignment_matches_markov_js(self):
        # Single sequence: ["<", "a", "b", ">"] with max_n = 2.
        # Raw pairs:
        #   span 4: ("<|a", "b|>") = 1
        #   span 3: ("<|a", "b") = 1, ("a", "b|>") = 1, ("<", "a|b") = 1, ("a|b", ">") = 1
        #   span 2: ("<", "a") = 1, ("a", "b") = 1, ("b", ">") = 1
        # Top-down MDL subtraction:
        #   span 4 ("<|a", "b|>") claims same-split children:
        #     ("<|a", "b") -> 0, ("a", "b|>") -> 0, ("a", "b") -> 0
        #   span 3 ("<", "a|b") claims ("<", "a") -> 0
        #   span 3 ("a|b", ">") claims ("b", ">") -> 0
        chain = Markov([[START, "a", "b", END]], max_n=2).build()

        self.assertEqual(chain.links["<|a"]["b|>"], 1)
        self.assertEqual(chain.links["<"]["a|b"], 1)
        self.assertEqual(chain.links["a|b"][">"], 1)

        # Subsumed same-split children are reduced to 0.
        self.assertEqual(chain.links["<|a"]["b"], 0)
        self.assertEqual(chain.links["a"]["b|>"], 0)
        self.assertEqual(chain.links["a"]["b"], 0)
        self.assertEqual(chain.links["<"]["a"], 0)
        self.assertEqual(chain.links["b"][">"], 0)

    def test_multi_order_continuation_merging_and_clamp_at_zero(self):
        # Two sentences sharing ("a", "b") but differing in prefix/suffix so
        # partial counts survive MDL subtraction across orders.
        groups = [
            [START, "x", "a", "b", "y", END],
            [START, "z", "a", "b", "w", END],
            [START, "x", "a", "c", END],
        ]
        chain = Markov(groups, max_n=2).build()

        # Every count in links must be non-negative (clamped at zero).
        for suffixes in chain.links.values():
            for count in suffixes.values():
                self.assertGreaterEqual(count, 0)

        # Querying tail ["x", "a"] merges order-1 ("a") and order-2 ("x|a") continuations.
        conts = dict(chain.get_weighted_continuations([START, "x", "a"]))
        self.assertTrue(len(conts) > 0)
        self.assertTrue(any(k.startswith("b") for k in conts))
        self.assertTrue(any(k.startswith("c") for k in conts))

    def test_deterministic_seeded_generation(self):
        text = (
            "Starbuck reports to Ahab. "
            "Stubb reports to Ahab. "
            "Ishmael knows Queequeg."
        )
        groups = tokenize_text(text)
        c1 = Markov(groups, max_n=3, rng=random.Random(42)).build()
        c2 = Markov(groups, max_n=3, rng=random.Random(42)).build()

        out1 = c1.generate_tokens(12)
        out2 = c2.generate_tokens(12)
        self.assertEqual(out1, out2)
        self.assertTrue(len(out1) >= 1)
        self.assertEqual(out1[0][0], START)
        self.assertEqual(out1[0][-1], END)

    def test_json_save_load_roundtrip(self):
        groups = tokenize_text(
            "Starbuck reports to Ahab. Queequeg knows Starbuck."
        )
        original = Markov(groups, max_n=3).build()

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "markov.json"
            original.save(path)
            reloaded = Markov.load(path)

        self.assertEqual(reloaded.max_n, original.max_n)
        # Reloaded chain should not carry raw token history, only compiled links.
        self.assertEqual(reloaded.tokens, [])
        for prefix in ([START], [START, "Starbuck"], ["Starbuck", "reports"]):
            self.assertEqual(
                sorted(reloaded.get_weighted_continuations(prefix)),
                sorted(original.get_weighted_continuations(prefix)),
            )

    def test_verbalize_triple_and_fallback_reply(self):
        chain = Markov(max_n=3, rng=random.Random(7))
        chain.add_text(
            "Starbuck reports to Ahab. Stubb reports to Ahab. "
            "Ishmael knows Queequeg. Queequeg knows Starbuck."
        )

        v1 = chain.verbalize_triple("Ishmael", "report", "Starbuck", rng=random.Random(1))
        self.assertIn("Ishmael", v1)
        self.assertIn("Starbuck", v1)
        self.assertIn("reports", v1)

        v2 = chain.verbalize_triple("Starbuck", "trust", "Ishmael", rng=random.Random(1))
        self.assertEqual(v2, "Starbuck trusts Ishmael.")

        fb = chain.fallback_reply(["tell", "me", "about", "Starbuck"], max_tokens=10, rng=random.Random(3))
        self.assertTrue(len(fb) > 0)
        self.assertIn("Starbuck", fb)

        # Empty detokenize / punctuation spacing sanity.
        self.assertEqual(detokenize([START, "Ahab", "knows", "Starbuck", ".", END]), "Ahab knows Starbuck.")


if __name__ == "__main__":
    unittest.main()
