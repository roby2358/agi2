import sys
import unittest
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIRECTORY))
from transformer_parser import answer_reporting


class ReportingParserTests(unittest.TestCase):
    def test_labeled_reporting_records(self):
        for file in ("training.txt", "eval.txt"):
            rows = (DIRECTORY / file).read_text(encoding="utf-8").splitlines()
            checked = 0
            for row in rows:
                facts, question, expected = (field.strip() for field in row.split("|"))
                if not question.startswith(("Does", "Who")) or "in this order" in question:
                    continue
                with self.subTest(row=row):
                    self.assertEqual(answer_reporting(facts, question), expected)
                checked += 1
            self.assertGreater(checked, 0)

    def test_repeated_fact_and_keyword_as_name(self):
        facts = "Who reports directly to Does. Who reports directly to Does."
        self.assertEqual(answer_reporting(facts, "Who is one hop above Who?"), "Does")

    def test_conflicting_or_malformed_facts(self):
        for facts in ("A reports directly to B. A reports directly to C.",
                      "A directly reports to B.", "A reports directly to B. Extra"):
            with self.subTest(facts=facts), self.assertRaises(ValueError):
                answer_reporting(facts, "Who is one hop above A?")

    def test_unsupported_question(self):
        with self.assertRaises(ValueError):
            answer_reporting("Ada reports directly to Jo.", "Who is three hops above Ada?")
