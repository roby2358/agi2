import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ccg_transformer import CCGTransformer
from chat_ccg import process_turn
from experiment import experiment
from markov import Markov


class Ex04IntegrationTests(unittest.TestCase):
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
