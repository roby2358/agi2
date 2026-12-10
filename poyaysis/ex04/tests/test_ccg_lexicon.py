import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ccg_lexicon import (
    Atom,
    CCGLexicon,
    Slash,
    decode_category,
    encode_category,
    parse_category,
)


class CCGLexiconTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lex = CCGLexicon()

    def test_deterministic_parse_and_single_token_validation(self):
        lex2 = CCGLexicon()
        self.assertEqual(
            set(self.lex.entries_by_surface.keys()),
            set(lex2.entries_by_surface.keys()),
        )
        self.assertEqual(self.lex.relations, lex2.relations)
        self.assertGreater(len(self.lex.entries_by_surface), 40)

        # Every declared surface form maps to a unique single BPE token ID.
        for surface, entry in self.lex.entries_by_surface.items():
            self.assertEqual(entry.token_id, self.lex.encode_single_token(surface))

    def test_category_parse_and_vector_roundtrip(self):
        cases = [
            "NP",
            "N",
            "PP/NP",
            "(S\\NP)/PP",
            "(S\\NP)/NP",
            "(N\\N)/(S\\NP)",
            "(N\\N)/(S/NP)",
            "NP/N",
            "N/N",
        ]
        for expr in cases:
            cat = parse_category(expr)
            vec = encode_category(cat)
            decoded = decode_category(vec)
            self.assertEqual(decoded, cat)

        self.assertEqual(
            parse_category("(S\\NP)/PP"),
            Slash(Slash(Atom("S"), "\\", Atom("NP")), "/", Atom("PP")),
        )

    def test_lemma_canonicalization_and_relation_axioms(self):
        self.assertEqual(self.lex.lookup_surface("reports").lemma, "report")
        self.assertEqual(self.lex.lookup_surface("knew").lemma, "know")
        self.assertEqual(self.lex.lookup_surface("known").features.get("voice"), "passive")

        report_id, report_ax, report_conv = self.lex.resolve_relation("report")
        above_id, above_ax, above_conv = self.lex.resolve_relation("above")
        under_id, under_ax, under_conv = self.lex.resolve_relation("under")
        know_id, know_ax, know_conv = self.lex.resolve_relation("know")

        self.assertTrue(report_ax.transitive)
        self.assertFalse(report_conv)
        self.assertEqual(above_id, report_id)
        self.assertTrue(above_conv)
        self.assertEqual(under_id, report_id)
        self.assertFalse(under_conv)
        self.assertFalse(know_ax.transitive)
        self.assertNotEqual(know_id, report_id)

    def test_open_vocabulary_entities_and_relations(self):
        # Unlisted single-token BPE words default to open NP entries bound by token ID.
        for word in ("Starbuck", "Ahab", "Pequod", "Nantucket", "whale"):
            entry = self.lex.lookup_surface(word)
            self.assertTrue(entry.is_open)
            self.assertEqual(entry.category, Atom("NP"))
            self.assertEqual(entry.token_id, self.lex.encode_single_token(word))
            self.assertEqual(self.lex.lookup_token_id(entry.token_id), entry)

        # Unlisted single-token verb/relation resolves as an open non-transitive relation.
        rel_id, rel_ax, is_conv = self.lex.resolve_relation("respect")
        self.assertEqual(rel_id, self.lex.encode_single_token("respect"))
        self.assertFalse(rel_ax.transitive)
        self.assertFalse(is_conv)


if __name__ == "__main__":
    unittest.main()
