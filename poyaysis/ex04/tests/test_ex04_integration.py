import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ccg_transformer import CCGTransformer
from chat_ccg import process_turn
from compile_ccg import compile_to_file
from experiment import experiment
from markov import Markov


class Ex04IntegrationTests(unittest.TestCase):
    def test_compile_weights_and_load_without_recompiling(self):
        with TemporaryDirectory() as tmp:
            corpus_path = Path(tmp) / "mini_corpus.txt"
            corpus_path.write_text(
                "Call me Ishmael. The white whale swam through the dark sea. "
                "Starbuck reports to Ahab.",
                encoding="utf-8",
            )
            weights_path = Path(tmp) / "ccg_weights.pt"
            compile_to_file(weights_path, corpus_path=corpus_path, max_n=2)
            self.assertTrue(weights_path.exists())

            fresh = CCGTransformer()
            loaded = CCGTransformer.from_weights(weights_path)
            self.assertTrue(torch.equal(fresh.embedding.weight, loaded.embedding.weight))
            self.assertTrue(torch.equal(fresh.block.w_pop, loaded.block.w_pop))
            self.assertGreater(loaded.markov.num_transitions, 0)

            loaded.read("Starbuck, who reports to Ahab, knows Ishmael.")
            self.assertTrue(loaded.ask("Does Starbuck report to Ahab?").answer)
            self.assertEqual(loaded.ask("Who does Starbuck know?").answer, ["Ishmael"])

            # Out-of-grammar prompt continues from the compiled MarkovFFN weights.
            fb = loaded.markov.fallback_reply(
                "Call me", loaded.lexicon.bpe, max_tokens=8, rng=random.Random(3)
            )
            self.assertTrue(len(fb) > 0)
            self.assertIn("Ishmael", fb)
    def test_isolated_two_process_experiment(self):
        summary = experiment()
        self.assertGreaterEqual(summary["probes_verified"], 20)
        self.assertGreater(summary["changed_by_edit"], 0)
        self.assertTrue(len(summary["verbalizations"]) > 0)
        self.assertTrue(len(summary["fallbacks"]) > 0)

    def test_repl_turn_storage_verbalization_and_markov_fallback(self):
        engine = CCGTransformer()
        chain = Markov(max_n=3, rng=random.Random(7))

        out1 = process_turn(
            engine,
            chain,
            "Starbuck, who reports to Ahab, knows Ishmael. Who reports to Ahab?",
            rng=random.Random(3),
        )
        self.assertTrue(any("[stored]" in line for line in out1))
        self.assertTrue(any("Starbuck" in line and "Ahab" in line for line in out1))

        out2 = process_turn(
            engine,
            chain,
            "What is between Starbuck and Ishmael?",
            rng=random.Random(3),
        )
        self.assertTrue(any("Starbuck" in line and "Ishmael" in line for line in out2))

        out3 = process_turn(
            engine,
            chain,
            "Tell me a tale about Starbuck?",
            rng=random.Random(3),
        )
        self.assertTrue(any("[markov fallback]" in line for line in out3))


if __name__ == "__main__":
    unittest.main()
