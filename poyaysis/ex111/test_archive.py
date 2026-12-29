import unittest
from archive import PEOPLE, construction, basis, prompt, read, render, judge
from checks import collision
import numpy as np


class Archive(unittest.TestCase):
    def test_split_and_contrast(self):
        x, y = construction((0, 1), 1)
        facts = x.reshape(-1, 8, 8)
        for groups in (facts.sum(1), facts.sum(2)):
            self.assertFalse(np.any(groups[:, :2].sum(1) == 2))
        d = np.zeros(64)
        d[[0, 9]] = 1
        d[[1, 8]] = -1
        np.testing.assert_allclose(x.T @ x @ d, 36 * d)
        self.assertLess(collision(basis(x, None)[:, :8], (0, 1), 1), 1e-9)
        self.assertGreater(collision(basis(x, y)[:, :8], (0, 1), 1), 1e-9)

    def test_same_words_change_assignment(self):
        def case(swap, order=False, delay=0, q=0):
            return prompt((0, 1), 1, swap, order, delay, q)

        self.assertCountEqual(
            " ".join(case(False)).split(), " ".join(case(True)).split()
        )
        x, _ = read(case(False), np.eye(64))
        y, _ = read(case(True), np.eye(64))
        z, q = read(case(False, True, 320, 1), np.eye(64))
        self.assertFalse(np.array_equal(x, y))
        np.testing.assert_array_equal(x, z)
        self.assertEqual(q, 1)

    def test_judge(self):
        for i in range(len(PEOPLE)):
            for label in (0, 1):
                self.assertEqual(judge(render(i, label)), (i, label))
            self.assertEqual(judge(render(i, 0.5)), (None, None))
