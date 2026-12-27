import unittest
import numpy as np
from study import neighbors, trials, disjoint_games, summarize


class Controls(unittest.TestCase):
    def test_stanza_breaks_and_poem_boundaries(self):
        groups = np.array([0, 0, 0, 0, 1, 1])
        positions = np.array([0, 1, 3, 4, 0, 1])
        self.assertEqual(neighbors(groups, positions).tolist(), [0, 2, 4])
        games = list(trials(groups, positions))
        self.assertEqual(len(games), 1)
        i, within, across = games[0]
        self.assertEqual(i, 0)
        self.assertEqual(within.tolist(), [3])
        self.assertEqual(across.tolist(), [5])

    def test_disjoint_both_sides(self):
        games = [(0, np.array([2, 3]), np.array([4, 5]))]
        rows = [[7], [8], [7], [9], [8], [7]]
        _, w, a = next(disjoint_games(games, rows))
        self.assertEqual(w.tolist(), [3])
        self.assertEqual(a.tolist(), [4])
        rows[1] = [7]
        self.assertFalse(list(disjoint_games(games, rows)))

    def test_orientation_and_ties(self):
        games = [(0, np.array([2]), np.array([3]))]
        matrix = np.array([[0, 1, 1, 0], [2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        out = summarize(games, np.array([0, 0, 0, 1]), {"probe": matrix})
        self.assertEqual(out["metrics"]["probe"]["macro"], [0.5, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
