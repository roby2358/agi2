import unittest
import numpy as np
from constants import Constants, T, V
from measure import reference, run
from procedure import Poem


class Port(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.book = Constants()

    def test_full_window(self):
        rows = np.random.default_rng(805).integers(0, V, (4, T))
        rows[0, :] = self.book.ids["月"]
        rows[1, :8] = [0, 4, 4, 4, 8, 4, 4, 4]
        rows[2, :] = np.resize([0, 8, 2, 1, 17, 4, 3], T)
        expected = reference(rows)
        actual = np.array(
            [[s.probabilities() for s in run(self.book, row)] for row in rows]
        )
        self.assertLess(abs(actual - expected).sum(-1).max() / 2, 1e-10)
        np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))

    def test_fallback_resumes(self):
        steps = run(self.book, [0, 4, 4, 4, 4, 3])
        self.assertEqual(
            [s.fallback for s in steps], [False, False, False, True, True, False]
        )
        self.assertEqual(set(np.flatnonzero(np.isfinite(steps[-1].copied))), {0, 3, 4})

    def test_interleaved(self):
        left, right = Poem(self.book), Poem(self.book)
        for i in range(7):
            left.append(i)
            right.append(20 + i)
        np.testing.assert_array_equal(
            left.append(7).probabilities(), run(self.book, range(8))[-1].probabilities()
        )

    def test_bad_token(self):
        poem = Poem(self.book)
        with self.assertRaises(ValueError):
            poem.append(V)
        self.assertEqual(poem.n, 0)
