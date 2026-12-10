import sys
import unittest
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantic_emb import SemanticEmbedding

TOKENIZER_PATH = Path(__file__).resolve().parents[2] / "tokenizer.json"


class SemanticEmbeddingTests(unittest.TestCase):
    def test_deterministic_ppmi_svd_and_similarity(self):
        bpe = Tokenizer.from_file(str(TOKENIZER_PATH))
        # Synthetic mini-corpus where `ship` and `boat` share identical contexts.
        corpus = (
            "The white whale followed the ship across the dark sea. "
            "The white whale followed the boat across the dark sea. "
            "Captain Ahab stood on the ship at sea. "
            "Captain Ahab stood on the boat at sea. "
            "Starbuck sailed the ship in the dark sea. "
            "Starbuck sailed the boat in the dark sea. "
        ) * 3

        e1 = SemanticEmbedding(vocab_size=bpe.get_vocab_size(), dim=16).compile_from_text(
            corpus, bpe, window=3, min_count=2
        )
        e2 = SemanticEmbedding(vocab_size=bpe.get_vocab_size(), dim=16).compile_from_text(
            corpus, bpe, window=3, min_count=2
        )

        self.assertTrue(e1.is_populated)
        self.assertTrue(torch.equal(e1.embedding.weight, e2.embedding.weight))

        ship_id = bpe.encode(" ship").ids[0]
        boat_id = bpe.encode(" boat").ids[0]
        # Unit-norm check
        self.assertAlmostEqual(float(e1.vector(ship_id).norm().item()), 1.0, places=5)
        self.assertAlmostEqual(float(e1.vector(boat_id).norm().item()), 1.0, places=5)
        # Identical context distribution -> very high cosine similarity
        self.assertGreater(e1.similarity(ship_id, boat_id), 0.9)

        nbrs = e1.nearest(ship_id, k=3)
        self.assertEqual(nbrs[0][0], boat_id)


if __name__ == "__main__":
    unittest.main()
