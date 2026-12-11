import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdl_hpsg import HPSGTransformer, experiment, parse_tdl


class TDLHPSGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_type_lattice_bitvector_unification(self):
        g = parse_tdl()
        pred_head = torch.tensor(g.cat_bitvectors["pred_head"])
        verb = torch.tensor(g.cat_bitvectors["verb"])
        v_part = torch.tensor(g.cat_bitvectors["v_part"])
        entity = torch.tensor(g.cat_bitvectors["entity_noun"])

        # Subtype unification: v_part <= verb <= pred_head
        self.assertTrue(torch.equal(torch.minimum(v_part, verb), v_part))
        self.assertTrue(torch.equal(torch.minimum(verb, pred_head), verb))
        # Disjoint categories unify to zero (unification failure)
        self.assertEqual(torch.minimum(entity, pred_head).sum().item(), 0.0)

    def test_compiler_is_deterministic(self):
        first = HPSGTransformer()
        second = HPSGTransformer()
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)

    @torch.inference_mode()
    def test_fact_and_question_paraphrase_invariance(self):
        fact_phrasings = [
            "Starbuck reports directly to Ahab.",
            "The brave first mate Starbuck always reports directly to Captain Ahab.",
            "Starbuck is under Ahab.",
            "Starbuck is below the old captain Ahab.",
            "Ahab is above Starbuck.",
            "Captain Ahab is over the first mate Starbuck.",
            "Ahab commanded Starbuck.",
            "Starbuck was commanded by Ahab.",
            "Starbuck followed Ahab.",
            "Ahab was followed by Starbuck.",
        ]
        wh_manager_questions = [
            "Who does Starbuck report to?",
            "Who does the brave first mate Starbuck report directly to?",
            "Who is Starbuck under?",
            "Who is above Starbuck?",
            "Who is over the first mate Starbuck?",
            "Who commanded Starbuck?",
            "Who was Starbuck commanded by?",
        ]
        wh_subordinate_questions = [
            "Who reports to Ahab?",
            "Who is under Ahab?",
            "Who was commanded by Ahab?",
            "Who does Ahab command?",
        ]
        polar_true_questions = [
            "Does Starbuck report to Ahab?",
            "Does Starbuck report directly to Ahab?",
            "Is Starbuck under Ahab?",
            "Is Ahab above Starbuck?",
            "Does Ahab command Starbuck?",
            "Is Starbuck commanded by Ahab?",
        ]
        polar_false_questions = [
            "Does Ahab report to Starbuck?",
            "Is Starbuck above Ahab?",
            "Is Ahab commanded by Starbuck?",
            "Does Starbuck know Ahab?",
        ]

        reader = HPSGTransformer().eval()
        reference = reader.compile_facts(fact_phrasings[0])
        for phrasing in fact_phrasings:
            with self.subTest(fact=phrasing):
                weights = reader.compile_facts(phrasing)
                self.assertTrue(torch.equal(weights, reference))

        engine = HPSGTransformer().eval()
        engine.memory.weight.copy_(reference)
        for q in wh_manager_questions:
            with self.subTest(q=q):
                self.assertEqual(engine.ask(q), {"kind": "wh", "answers": ["Ahab"]})
        for q in wh_subordinate_questions:
            with self.subTest(q=q):
                self.assertEqual(engine.ask(q), {"kind": "wh", "answers": ["Starbuck"]})
        for q in polar_true_questions:
            with self.subTest(q=q):
                self.assertEqual(engine.ask(q), {"kind": "polar", "answer": True})
        for q in polar_false_questions:
            with self.subTest(q=q):
                self.assertEqual(engine.ask(q), {"kind": "polar", "answer": False})

    @torch.inference_mode()
    def test_negation_suppresses_fact_compilation(self):
        engine = HPSGTransformer().eval()
        negated = (
            "Starbuck does not report to Stubb. "
            "Ahab is never under Starbuck. "
            "Stubb was not commanded by Flask. "
            "Ishmael does not know Ahab."
        )
        weights = engine.compile_facts(negated)
        self.assertEqual(weights.abs().sum().item(), 0.0)

    @torch.inference_mode()
    def test_multiple_relations_do_not_interfere(self):
        engine = HPSGTransformer().eval()
        weights = engine.compile_facts("Starbuck reports to Ahab. Ishmael knows Queequeg.")
        engine.memory.weight.copy_(weights)
        self.assertEqual(engine.ask("Who does Starbuck report to?"), {"kind": "wh", "answers": ["Ahab"]})
        self.assertEqual(engine.ask("Who does Ishmael know?"), {"kind": "wh", "answers": ["Queequeg"]})
        self.assertEqual(engine.ask("Does Ishmael report to Queequeg?"), {"kind": "polar", "answer": False})
        self.assertEqual(engine.ask("Does Starbuck know Ahab?"), {"kind": "polar", "answer": False})

    @torch.inference_mode()
    def test_transitive_chains_vs_direct_and_intransitive_relations(self):
        engine = HPSGTransformer().eval()
        facts = (
            "Starbuck reports to Ahab. "
            "Ishmael reports to Starbuck. "
            "Queequeg knows Starbuck. "
            "Starbuck knows Ahab."
        )
        engine.memory.weight.copy_(engine.compile_facts(facts))
        # Transitive reporting chain (2 hops)
        self.assertEqual(engine.ask("Is Ahab over Ishmael?"), {"kind": "polar", "answer": True})
        self.assertEqual(engine.ask("Is Ishmael under Ahab?"), {"kind": "polar", "answer": True})
        self.assertEqual(engine.ask("Does Ishmael report to Ahab?"), {"kind": "polar", "answer": True})
        self.assertEqual(sorted(engine.ask("Who is above Ishmael?")["answers"]), ["Ahab", "Starbuck"])
        self.assertEqual(sorted(engine.ask("Who is under Ahab?")["answers"]), ["Ishmael", "Starbuck"])
        # 'directly' restricts report_rel to 1 hop
        self.assertEqual(engine.ask("Does Ishmael report directly to Ahab?"), {"kind": "polar", "answer": False})
        self.assertEqual(engine.ask("Does Ishmael report directly to Starbuck?"), {"kind": "polar", "answer": True})
        self.assertEqual(engine.ask("Who does Ishmael report directly to?"), {"kind": "wh", "answers": ["Starbuck"]})
        # know_rel is non-transitive
        self.assertEqual(engine.ask("Does Queequeg know Starbuck?"), {"kind": "polar", "answer": True})
        self.assertEqual(engine.ask("Does Queequeg know Ahab?"), {"kind": "polar", "answer": False})

    def test_rejects_unknown_tokens_and_declarative_queries(self):
        engine = HPSGTransformer().eval()
        with self.assertRaises(ValueError):
            engine.ask("Who teleports Starbuck?")
        with self.assertRaises(ValueError):
            engine.ask("Starbuck reports to Ahab.")

    @torch.inference_mode()
    def test_stick_breaking_clause_barrier_and_recency_bias(self):
        engine = HPSGTransformer().eval()
        # A preceding '?' must break the leftward stick with zero value, so the
        # following declarative clause still compiles as a positive fact.
        mixed = "Who reports to Ahab? Starbuck reports to Queequeg."
        weights = engine.compile_facts(mixed)
        engine.memory.weight.copy_(weights)
        self.assertEqual(engine.ask("Who does Starbuck report directly to?"), {"kind": "wh", "answers": ["Queequeg"]})
        self.assertEqual(engine.ask("Does Starbuck report directly to Ahab?"), {"kind": "polar", "answer": False})

        # Recency bias: with two entities to the left of the predicate, leftward
        # stick-breaking breaks on the nearest entity (Starbuck) and suppresses Ahab.
        recency = HPSGTransformer().eval()
        recency.memory.weight.copy_(recency.compile_facts("Ahab Starbuck reports to Queequeg."))
        self.assertEqual(recency.ask("Who does Starbuck report directly to?"), {"kind": "wh", "answers": ["Queequeg"]})
        self.assertEqual(recency.ask("Does Ahab report directly to Queequeg?"), {"kind": "polar", "answer": False})

    def test_isolated_subprocess_experiment(self):
        experiment()


if __name__ == "__main__":
    unittest.main()
