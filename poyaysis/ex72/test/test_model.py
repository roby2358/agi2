import unittest
from pathlib import Path

import torch

from model import Q1, Query, compile_query, frame
from test.oracle import oracle

Q2 = {"group_by": "shape", "where_field": "color", "equals": "red"}
BAD = [
    {},
    None,
    {**Q1, "extra": True},
    {**Q1, "equals": "red"},
    {**Q1, "group_by": "shape"},
    {**Q1, "where_field": "note"},
    {**Q1, "group_by": []},
    {**Q1, "group_by": "tag"},
]


class Canonical(unittest.TestCase):
    def test_example(self):
        torch.set_num_threads(1)
        raw = Path("example.txt").read_bytes()
        self.assertEqual(oracle(raw, Q1), ([[1, 0], [0, 0], [0, 1], [0, 0]], [1, 1]))
        self.assertEqual(
            oracle(raw, Q2), ([[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]], [1, 1, 0])
        )
        self.assertEqual(
            compile_query(Q1, torch.float64)(frame(raw)).tolist(), oracle(raw, Q1)[0]
        )

    def test_invalid(self):
        for spec in BAD:
            with self.assertRaises(ValueError):
                Query(spec, torch.float64)

    def test_individual_bindings(self):
        import json

        from test.cases import cases, raw
        from test.oracle import DOMAINS

        torch.set_num_threads(1)
        encoder = compile_query(Q1, torch.float64)[0]
        for batches in cases().values():
            for lines in batches:
                objects = map(json.loads, lines)
                expected = [
                    [
                        int(obj[key] == value)
                        for key, domain in DOMAINS.items()
                        for value in domain
                    ]
                    for obj in objects
                ]
                actual = encoder(frame(raw(lines))).tolist()
                self.assertEqual(actual, expected, lines)

    def test_same_ordinal(self):
        torch.set_num_threads(1)
        encoder = compile_query(Q1, torch.float64)[0]
        line = b'{"note":"shape","color":"red","tag":"circle","shape":"triangle"}'
        self.assertEqual(
            encoder.ordinals(frame(line)).tolist()[0],
            [
                [0, 0, 0, 0, 0, 0, 0],
                [1, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 0, 1],
            ],
        )
        self.assertEqual(encoder(frame(line)).tolist(), [[1, 0, 0, 0, 1]])

    def test_framing(self):
        for invalid in (b"", b"a" * 129, b"a\n" * 65, b"\xff", b"a\n\nb"):
            with self.assertRaises(ValueError):
                frame(invalid)
        self.assertTrue(torch.equal(frame(b"a"), frame(b"a\n")))
