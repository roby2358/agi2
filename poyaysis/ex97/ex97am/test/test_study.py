import unittest
from study import PEOPLE, TEMPLATES, cases, compile_table, score, singleton, tokenizer


class RoleTest(unittest.TestCase):
    def test_names_disjoint(self):
        tok = tokenizer()
        self.assertEqual(len({singleton(tok, x) for x in PEOPLE}), len(PEOPLE))

    def test_swap_changes_label_without_changing_tokens(self):
        examples = list(cases(tokenizer(), PEOPLE[:4], TEMPLATES["canonical"]))
        left, right = examples[0], examples[4]
        self.assertEqual(sorted(left[0][0]), sorted(right[0][0]))
        self.assertNotEqual(left[-1], right[-1])

    def test_unseen_ties(self):
        examples = cases(tokenizer(), PEOPLE[4:], TEMPLATES["canonical"])
        self.assertEqual(
            score(compile_table([], "local"), examples, "local")["accuracy"], 0.5
        )
