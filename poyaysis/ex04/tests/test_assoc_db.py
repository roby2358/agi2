import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from assoc_db import AssociativeMemoryFFN, decode_id, encode_id


class AssociativeMemoryFFNTests(unittest.TestCase):
    def test_exact_12bit_bipolar_encoding_roundtrip(self):
        for tid in (0, 1, 7, 42, 1023, 2048, 4095):
            self.assertEqual(decode_id(encode_id(tid)), tid)
        with self.assertRaises(ValueError):
            encode_id(4096)

    def test_three_way_queries_and_verification(self):
        db = AssociativeMemoryFFN(max_slots=32)
        # Arbitrary open BPE token IDs (no closed entity/predicate table).
        starbuck, ahab, stubb, ishmael = 101, 202, 303, 404
        report, know, trust = 1500, 2500, 3500

        db.write_batch([
            (starbuck, report, ahab),
            (stubb, report, ahab),
            (ishmael, report, starbuck),
            (starbuck, know, ishmael),
            (starbuck, trust, ahab),
        ])

        # (t0, rel, ?)
        self.assertEqual(db.query_object(starbuck, report), [ahab])
        self.assertEqual(db.query_object(starbuck, know), [ishmael])
        self.assertEqual(db.query_object(ahab, report), [])

        # (?, rel, t1)
        self.assertEqual(set(db.query_subject(report, ahab)), {starbuck, stubb})
        self.assertEqual(db.query_subject(know, ishmael), [starbuck])

        # (t0, ?, t1)
        self.assertEqual(set(db.query_relation(starbuck, ahab)), {report, trust})
        self.assertEqual(db.query_relation(starbuck, ishmael), [know])
        self.assertEqual(db.query_relation(ahab, ishmael), [])

        # (t0, rel, t1) verification
        self.assertTrue(db.verify(starbuck, report, ahab))
        self.assertFalse(db.verify(ahab, report, starbuck))
        self.assertFalse(db.verify(ishmael, report, ahab, direct_only=True, transitive=True))

    def test_transitive_chaining_cycle_safety_and_intransitive_separation(self):
        db = AssociativeMemoryFFN(max_slots=32)
        a, b, c, d = 10, 20, 30, 40
        report, know = 500, 600

        # Cycle on report: a -> b -> c -> a, plus branch d -> b.
        db.write_batch([
            (a, report, b),
            (b, report, c),
            (c, report, a),
            (d, report, b),
            # 2-hop chain on intransitive relation know: a -> b -> c
            (a, know, b),
            (b, know, c),
        ])

        # Transitive forward & reverse terminate cleanly despite cycle.
        self.assertEqual(set(db.query_object(d, report, transitive=True)), {b, c, a})
        self.assertTrue(db.verify(d, report, a, transitive=True))
        self.assertFalse(db.verify(d, report, a, direct_only=True, transitive=True))
        self.assertEqual(set(db.query_subject(report, c, transitive=True)), {b, a, d})

        # Intransitive relation does NOT chain 2 hops.
        self.assertEqual(db.query_object(a, know, transitive=False), [b])
        self.assertFalse(db.verify(a, know, c, transitive=False))

    def test_edit_replace_and_state_dict_isolation(self):
        db = AssociativeMemoryFFN(max_slots=16)
        starbuck, ahab, stubb, report = 11, 22, 33, 444

        db.write_triple(starbuck, report, ahab)
        # Idempotent duplicate write does not add a second slot.
        db.write_triple(starbuck, report, ahab)
        self.assertEqual(len(db.list_triples()), 1)

        # Functional edit replaces Ahab with Stubb.
        db.write_triple(starbuck, report, stubb, replace_subject_rel=True)
        self.assertEqual(db.list_triples(), [(starbuck, report, stubb)])
        self.assertFalse(db.verify(starbuck, report, ahab))
        self.assertTrue(db.verify(starbuck, report, stubb))

        # Save only weights_only state_dict and reload into a fresh module.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "assoc_db.pt"
            torch.save(db.state_dict(), path)

            fresh = AssociativeMemoryFFN(max_slots=16)
            self.assertEqual(fresh.list_triples(), [])
            fresh.load_state_dict(torch.load(path, weights_only=True))
            self.assertEqual(fresh.list_triples(), [(starbuck, report, stubb)])
            self.assertEqual(fresh.query_object(starbuck, report), [stubb])


if __name__ == "__main__":
    unittest.main()
