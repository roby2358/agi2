import unittest
from study import prompt, score


class StudyTest(unittest.TestCase):
    def test_multiset(self):
        a, b = [prompt("father", True, i) for i in (0, 1)]
        self.assertEqual(sorted(a.split()), sorted(b.split()))
        self.assertTrue(a.startswith("the father heard"))
        self.assertTrue(b.startswith("the father saw"))

    def test_margin(self):
        self.assertEqual(score([2, 3, 3], [[2], [3]], 1), 1)
        self.assertEqual(score([2, 3], [[2], [3]], 1), 0)
