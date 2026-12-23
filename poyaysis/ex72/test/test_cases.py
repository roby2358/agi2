import json
import unittest
from collections import Counter

from test.cases import PRINTABLE, cases, raw
from test.oracle import DOMAINS


class Grammar(unittest.TestCase):
    def test_manifest(self):
        families = cases()
        self.assertEqual(len(families["exhaustive"]), 456)
        self.assertEqual(len(families["ordered_pairs"]), 36)
        a, b = families["contrasts"]
        self.assertEqual(Counter(raw(a)), Counter(raw(b)))
        for family, batches in families.items():
            if family.startswith("random"):
                self.assertEqual(sum(map(len, batches)), 5000)
                self.assertTrue(
                    any(len(line) == 128 for batch in batches for line in batch)
                )
            for batch in batches:
                self.assertTrue(1 <= len(batch) <= 64)
                for line in batch:
                    self.check_record(line)

    def check_record(self, line):
        self.assertTrue(1 <= len(line) <= 128 and line.isascii())
        pairs = json.loads(line, object_pairs_hook=list)
        obj = dict(pairs)
        self.assertEqual(len(obj), len(pairs))
        for key, domain in DOMAINS.items():
            self.assertIn(obj.pop(key), domain)
        self.assertTrue(obj.keys() <= {"note", "tag"})
        for value in obj.values():
            self.assertTrue(len(value) <= 32 and set(value) <= set(PRINTABLE))
