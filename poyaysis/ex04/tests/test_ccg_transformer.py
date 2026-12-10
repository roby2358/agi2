import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ccg_transformer import CCGTransformer, OutOfGrammarError


class CCGTransformerTests(unittest.TestCase):
    def test_compiler_is_deterministic(self):
        m1 = CCGTransformer()
        m2 = CCGTransformer()
        self.assertTrue(torch.equal(m1.embedding.weight, m2.embedding.weight))
        self.assertTrue(torch.equal(m1.block.w_pop, m2.block.w_pop))
        self.assertTrue(torch.equal(m1.block.w_comp_left, m2.block.w_comp_left))
        self.assertTrue(torch.equal(m1.block.w_comp_right, m2.block.w_comp_right))

    def test_active_passive_converse_and_modifier_paraphrase_invariance(self):
        paraphrases = [
            "Starbuck reports to Ahab.",
            "The brave first mate Starbuck always reports directly to Ahab.",
            "Ahab is above Starbuck.",
            "Ahab is over Starbuck.",
            "Starbuck is under Ahab.",
        ]
        reference = None
        for text in paraphrases:
            m = CCGTransformer()
            sd = m.read(text)
            self.assertEqual(m.list_triples_readable(), [("Starbuck", "report", "Ahab")])
            if reference is None:
                reference = sd
            else:
                for k in reference:
                    self.assertTrue(torch.equal(reference[k], sd[k]), f"Mismatch on {text!r}")

        # Passive voice for know / follow / command
        m_pass = CCGTransformer()
        m_pass.read("Starbuck is known by Ishmael. Ahab is followed by Starbuck.")
        self.assertEqual(
            set(m_pass.list_triples_readable()),
            {("Ishmael", "know", "Starbuck"), ("Starbuck", "follow", "Ahab")},
        )

    def test_negation_suppresses_fact_writing(self):
        m = CCGTransformer()
        m.read(
            "Starbuck reports to Ahab. "
            "Stubb does not report to Starbuck. "
            "Ishmael never knows Fedallah."
        )
        self.assertEqual(m.list_triples_readable(), [("Starbuck", "report", "Ahab")])
        self.assertFalse(m.ask("Does Stubb report to Starbuck?").answer)
        self.assertFalse(m.ask("Does Ishmael know Fedallah?").answer)

    def test_relative_clauses_and_np_coordination(self):
        m = CCGTransformer()
        m.read(
            "Starbuck, who reports to Ahab, knows Ishmael. "
            "Stubb and Flask report to Ahab."
        )
        self.assertEqual(
            set(m.list_triples_readable()),
            {
                ("Starbuck", "report", "Ahab"),
                ("Starbuck", "know", "Ishmael"),
                ("Stubb", "report", "Ahab"),
                ("Flask", "report", "Ahab"),
            },
        )
        self.assertEqual(
            set(m.ask("Who reports to Ahab?").answer),
            {"Starbuck", "Stubb", "Flask"},
        )
        self.assertEqual(m.ask("Who does Starbuck know?").answer, ["Ishmael"])

    def test_object_relative_clause(self):
        m = CCGTransformer()
        m.read("Starbuck, that Ishmael knows, reports to Ahab.")
        self.assertEqual(
            set(m.list_triples_readable()),
            {
                ("Ishmael", "know", "Starbuck"),
                ("Starbuck", "report", "Ahab"),
            },
        )

    def test_three_way_queries_and_transitive_vs_direct_and_intransitive(self):
        m = CCGTransformer()
        m.read(
            "Starbuck reports to Ahab. "
            "Ishmael reports to Starbuck. "
            "Starbuck knows Ahab. "
            "Queequeg knows Starbuck."
        )

        # (t0, rel, ?)
        self.assertEqual(set(m.ask("Who does Ishmael report to?").answer), {"Starbuck", "Ahab"})
        self.assertEqual(m.ask("Who does Ishmael report directly to?").answer, ["Starbuck"])

        # (?, rel, t1)
        self.assertEqual(set(m.ask("Who reports to Ahab?").answer), {"Starbuck", "Ishmael"})
        self.assertEqual(m.ask("Who reports directly to Ahab?").answer, ["Starbuck"])

        # Converse wh-query: Who is above Ishmael?
        self.assertEqual(set(m.ask("Who is above Ishmael?").answer), {"Starbuck", "Ahab"})

        # (t0, ?, t1)
        self.assertEqual(
            set(m.ask("What is between Starbuck and Ahab?").answer),
            {"report", "know"},
        )

        # Yes/No transitive vs. direct vs. intransitive
        self.assertTrue(m.ask("Does Ishmael report to Ahab?").answer)
        self.assertFalse(m.ask("Does Ishmael report directly to Ahab?").answer)
        self.assertTrue(m.ask("Is Ahab above Ishmael?").answer)
        self.assertFalse(m.ask("Does Queequeg know Ahab?").answer)

    def test_open_vocabulary_entities_and_out_of_grammar_rejection(self):
        m = CCGTransformer()
        # Pequod and Nantucket are NOT listed in lexicon.ccg — open BPE tokens!
        m.read("Pequod knows Nantucket. Nantucket is followed by Pequod.")
        self.assertEqual(
            set(m.list_triples_readable()),
            {("Pequod", "know", "Nantucket"), ("Pequod", "follow", "Nantucket")},
        )
        self.assertTrue(m.ask("Does Pequod follow Nantucket?").answer)
        self.assertTrue(m.ask("Does Pequod know Nantucket?").answer)

        with self.assertRaises(OutOfGrammarError):
            m.ask("Starbuck reports to Ahab.")
        with self.assertRaises(OutOfGrammarError):
            m.ask("Tell me a sea story.")

    def test_general_copula_spatial_and_open_relations(self):
        m = CCGTransformer()
        m.read(
            "Ahab is Captain. "
            "Starbuck is first mate. "
            "Pequod is a ship. "
            "A ship is a boat. "
            "Ahab is on the Pequod. "
            "Pequod is in Nantucket. "
            "Ahab has a ship."
        )
        self.assertTrue(m.ask("Is Ahab Captain?").answer)
        self.assertTrue(m.ask("Is Starbuck mate?").answer)
        self.assertEqual(m.ask("Who is Captain?").answer, ["Ahab"])
        self.assertEqual(m.ask("What is Ahab?").answer, ["Captain"])
        # Transitive IS-A inheritance: Pequod -> ship -> boat
        self.assertTrue(m.ask("Is Pequod a ship?").answer)
        self.assertTrue(m.ask("Is Pequod a boat?").answer)
        self.assertEqual(set(m.ask("What is Pequod?").answer), {"ship", "boat"})
        # Spatial & possessive relations
        self.assertTrue(m.ask("Is Ahab on the Pequod?").answer)
        self.assertEqual(m.ask("Who is on the Pequod?").answer, ["Ahab"])
        self.assertTrue(m.ask("Is Pequod in Nantucket?").answer)
        self.assertTrue(m.ask("Does Ahab have a ship?").answer)


if __name__ == "__main__":
    unittest.main()
