import unittest
import numpy as np

from compile_model import Relations, successor_contrast
from corpus import NL, START, V, encode
from lexical import tokenizer
from model import load, relation_queries, suffix_codes


class RelationsTest(unittest.TestCase):
    def test_append_equals_batch(self):
        seqs = [[0, 2, 3, 4, 2, 3, 4, 5], [0, 2, 3, 5, 2, 3, 4]]
        batch = Relations(6)
        batch.add(seqs)
        streaming = Relations(6)
        for seq in seqs:
            streaming.add([seq])
        self.assertEqual(streaming.rows, batch.rows)
        np.testing.assert_allclose(streaming.grams, batch.grams, atol=1e-12)
        rows = np.vstack([batch.matrix(r, list(r)).toarray() for r in batch.rows])
        x = np.log1p(rows)
        np.testing.assert_allclose(streaming.grams, x.T @ x, atol=1e-12)

    def test_boundaries(self):
        seq = [START, 2, 3, NL, 4, 5, 6]
        r = Relations(7)
        r.add([seq])
        self.assertEqual([len(rows) for rows in r.rows], [3, 1])
        self.assertEqual(r.rows[1][6 + (V + 1) * 5], {6: 1})
        codes = dict(suffix_codes(np.asarray([seq])))
        self.assertEqual(codes[2][0, 3], 0)

    def test_core_head_dimensions_and_context(self):
        tok = tokenizer()
        model = load("loop")
        self.assertEqual(model["keys"].shape, (2, V, 64))
        self.assertEqual(model["values"].shape, (2, 128, 64))
        ids = np.asarray([encode(tok, "i hear the birds")])
        q = relation_queries(ids, model)
        self.assertEqual(q.shape, (2, 1, ids.shape[1], 64))
        last_two = relation_queries(ids[:, -2:], model)
        np.testing.assert_allclose(q[0, :, -1], last_two[0, :, -1], atol=1e-6)
        np.testing.assert_equal(q[1, :, -1], last_two[1, :, -1])
        self.assertEqual(model["out"].shape, (2, 64, 128))
        self.assertFalse(any(key in model for key in ("codes3", "codes4", "codes5")))

    def test_extra_successor_information(self):
        # Token 3 can lead to 4 or 5. Its predecessor resolves which.
        r = Relations(6)
        r.add([[0, 2, 3, 4], [0, 5, 3, 5]])
        m = r.compile(4)
        offsets = successor_contrast(r, m, np.eye(6))
        np.testing.assert_allclose(offsets[0], [0, 0, 0, 0, 0.5, -0.5])
        np.testing.assert_allclose(offsets[1], -offsets[0])
