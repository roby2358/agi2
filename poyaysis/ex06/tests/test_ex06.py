"""Unit tests for ex06 Two-Way HPSG/TDL Stochastic Parrot Transformer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

EX06_DIR = Path(__file__).resolve().parents[1]
if str(EX06_DIR) not in sys.path:
    sys.path.insert(0, str(EX06_DIR))

import torch
import torch.nn as nn

from morphology import inflect_verb, lemmatize_verb
from parrot_hpsg import TwoWayHPSGParrotTransformer


class TestMorphology(unittest.TestCase):
    def test_regular_and_silent_e(self) -> None:
        self.assertEqual(lemmatize_verb("chases"), "chase")
        self.assertEqual(lemmatize_verb("chased"), "chase")
        self.assertEqual(inflect_verb("chase"), ("chase", "chases", "chased") if False else inflect_verb("chased"))
        f = inflect_verb("chased")
        self.assertEqual((f.base, f.fin, f.part), ("chase", "chases", "chased"))

    def test_irregular_and_particle(self) -> None:
        f = inflect_verb("eaten")
        self.assertEqual((f.base, f.fin, f.part), ("eat", "eats", "eaten"))
        f2 = inflect_verb("reports to")
        self.assertEqual((f2.base, f2.fin, f2.part), ("report to", "reports to", "reported to"))
        f3 = inflect_verb("studied")
        self.assertEqual((f3.base, f3.fin, f3.part), ("study", "studies", "studied"))


class TestTwoWayHPSGParrot(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TwoWayHPSGParrotTransformer()

    def test_architecture_constraints(self) -> None:
        # No LayerNorm, no positional embeddings, zero trainable parameters
        for m in self.model.modules():
            self.assertNotIsInstance(m, nn.LayerNorm)
        self.assertFalse(hasattr(self.model, "pos_emb"))
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))
        self.assertEqual(len(self.model.grammar.realization_rules), 9)

    def test_active_passive_and_modifiers_parse(self) -> None:
        self.model.respond("The brave captain chases the white whale.", seed_int=0)
        self.model.respond("Starbuck is respected by Ishmael.", seed_int=0)
        self.model.respond("Ahab is reported to by Starbuck.", seed_int=0)
        self.assertEqual(
            self.model.dump_facts(),
            [
                ("captain", "chase", "whale"),
                ("Ishmael", "respect", "Starbuck"),
                ("Starbuck", "report to", "Ahab"),
            ],
        )

    def test_multi_sentence_stick_breaking_isolation(self) -> None:
        self.model.respond(
            "Ahab chases Moby. Moby fears Ishmael. Starbuck respects Ahab.",
            seed_int=0,
        )
        self.assertEqual(
            self.model.dump_facts(),
            [
                ("Ahab", "chase", "Moby"),
                ("Moby", "fear", "Ishmael"),
                ("Starbuck", "respect", "Ahab"),
            ],
        )

    def test_in_transformer_question_detection_and_qa(self) -> None:
        self.model.respond("Ahab chases Moby. Starbuck reports to Ahab.", seed_int=0)
        n_before = len(self.model.dump_facts())

        # Questions must set is_ques=1 inside forward() and NOT add facts to DB
        cases = [
            ("Who chases Moby?", "Ahab."),
            ("What does Ahab chase?", "Moby."),
            ("Who is chased by Ahab?", "Moby."),
            ("Does Ahab chase Moby?", "Yes."),
            ("Is Moby chased by Ahab?", "Yes."),
            ("Does Starbuck report to Ahab?", "Yes."),
            ("Is Ahab reported to by Starbuck?", "Yes."),
            ("Does Moby chase Ahab?", "No."),
            ("Who chases Ishmael?", "Unknown."),
        ]
        for q, expected in cases:
            ans, res = self.model.respond(q, seed_int=0)
            self.assertEqual(float(res["is_ques"].item()), 1.0, msg=f"Failed is_ques on {q!r}")
            self.assertEqual(ans, expected, msg=f"Wrong answer for {q!r}")

        self.assertEqual(len(self.model.dump_facts()), n_before)

    def test_stochastic_parrot_modes_and_pivots(self) -> None:
        self.model.respond("Ahab chases Moby.", seed_int=0)
        self.model.respond("Moby fears Ishmael.", seed_int=0)

        # Sweep seeds on "Ahab chases Moby." and verify we hit all response modes
        # and both subject ("Ahab") and object ("Moby") pivots!
        modes_seen: set[str] = set()
        outputs_seen: set[str] = set()
        for seed in range(48):
            out, res = self.model.respond("Ahab chases Moby.", seed_int=seed)
            self.assertEqual(float(res["is_ques"].item()), 0.0)
            mode = self.model.grammar.gen_modes[int(res["mode_idx"].item())]
            modes_seen.add(mode)
            outputs_seen.add(out)

        self.assertTrue({"active_decl", "passive_decl", "yn_ques", "wh_subj_ques", "wh_obj_ques"}.issubset(modes_seen))
        # Should include facts with Ahab as subject AND facts with Moby as subject
        self.assertTrue(any("Moby fears Ishmael" in o or "Ishmael is feared by Moby" in o or "Does Moby fear Ishmael?" in o for o in outputs_seen))
        self.assertTrue(any("Ahab chases Moby" in o or "Moby is chased by Ahab" in o or "Does Ahab chase Moby?" in o for o in outputs_seen))

    def test_empty_pivot_fallback_inverts_to_passive(self) -> None:
        # Turn 1: seed=1 picks pivot_bit=1 (object "Moby"), which has 0 outgoing facts yet
        out, res = self.model.respond("Ahab chases Moby.", seed_int=1)
        self.assertEqual(out, "Moby is chased by Ahab.")
        self.assertEqual(self.model.grammar.gen_modes[int(res["mode_idx"].item())], "passive_decl")

    def test_two_way_round_trip(self) -> None:
        """Every generated parrot output must be parseable back by the same model."""
        self.model.respond("Ahab chases Moby. Moby fears Ishmael.", seed_int=0)
        generated = [self.model.respond("Ahab chases Moby.", seed_int=s)[0] for s in range(24)]

        fresh = TwoWayHPSGParrotTransformer()
        fresh.respond("Ahab chases Moby. Moby fears Ishmael.", seed_int=0)
        for sent in set(generated):
            reply, res = fresh.respond(sent, seed_int=0)
            self.assertTrue(len(reply) > 0, msg=f"Failed round-trip on {sent!r}")
            if sent.endswith("?"):
                self.assertEqual(float(res["is_ques"].item()), 1.0, msg=f"Missed question on {sent!r}")
                # Any question generated from a known fact should answer Yes or a known entity!
                self.assertNotEqual(reply, "Unknown.", msg=f"Unknown on generated question {sent!r}")
                self.assertNotEqual(reply, "No.", msg=f"No on generated true YN question {sent!r}")

    def test_multi_fact_selection_by_seed(self) -> None:
        self.model.respond("Ahab chases Moby. Ahab respects Starbuck. Ahab knows Ishmael.", seed_int=0)
        # pivot_bit=0 (even), mode_3=0 (active_decl): seeds 0, 24, 48 pick fact indices 0, 1, 2
        outs = {
            self.model.respond("Ahab chases Moby.", seed_int=0)[0],
            self.model.respond("Ahab chases Moby.", seed_int=24)[0],
            self.model.respond("Ahab chases Moby.", seed_int=48)[0],
        }
        self.assertEqual(
            outs,
            {"Ahab chases Moby.", "Ahab respects Starbuck.", "Ahab knows Ishmael."},
        )

    def test_multi_token_nouns_and_prepositional_verbs(self) -> None:
        self.model.respond("Captain Ahab looks at Moby Dick.", seed_int=0)
        self.model.respond("Moby Dick waits for Doctor Watson.", seed_int=0)
        self.model.respond("New York believes in ice-cream.", seed_int=0)

        self.assertEqual(
            self.model.dump_facts(),
            [
                ("Captain Ahab", "look at", "Moby Dick"),
                ("Moby Dick", "wait for", "Doctor Watson"),
                ("New York", "believe in", "ice-cream"),
            ],
        )

        # Passive & question QA on multi-token nouns + general prepositional verbs
        self.assertEqual(self.model.respond("Who looks at Moby Dick?", seed_int=0)[0], "Captain Ahab.")
        self.assertEqual(self.model.respond("What does Captain Ahab look at?", seed_int=0)[0], "Moby Dick.")
        self.assertEqual(self.model.respond("Is Moby Dick looked at by Captain Ahab?", seed_int=0)[0], "Yes.")
        self.assertEqual(self.model.respond("Does New York believe in ice-cream?", seed_int=0)[0], "Yes.")
        self.assertEqual(self.model.respond("Does Captain Ahab wait for Moby Dick?", seed_int=0)[0], "No.")

        # Passive realization with multi-token noun + prepositional verb
        out, _ = self.model.respond("Captain Ahab looks at Moby Dick.", seed_int=2)
        self.assertEqual(out, "Moby Dick is looked at by Captain Ahab.")

        # Passive input with multi-token noun + prepositional verb
        self.model.respond("Doctor Watson is talked about by Captain Ahab.", seed_int=0)
        self.assertEqual(
            self.model.respond("Who talks about Doctor Watson?", seed_int=0)[0],
            "Captain Ahab.",
        )

    def test_copula_sentences_and_questions(self) -> None:
        self.model.respond("Ahab is a captain. The sky is blue. Cats are mammals.", seed_int=0)
        self.assertEqual(
            self.model.dump_facts(),
            [
                ("Ahab", "be", "captain"),
                ("sky", "be", "blue"),
                ("Cats", "be", "mammals"),
            ],
        )
        self.assertEqual(self.model.respond("Who is a captain?", seed_int=0)[0], "Ahab.")
        self.assertEqual(self.model.respond("What is Ahab?", seed_int=0)[0], "Captain.")
        self.assertEqual(self.model.respond("What is the sky?", seed_int=0)[0], "Blue.")


if __name__ == "__main__":
    unittest.main()
