import unittest
import numpy as np
from spaces import residuals, unseen, projected_scores, credit, margins, contexts
from select_space import select
from write import writes


class Spaces(unittest.TestCase):
    def test_novelty_excludes_cross_answers_and_unknown_cues(self):
        held = np.ones((3, 2, 10), int)
        held[:, :, 6:9] = [[2, 3, 4], [5, 3, 6]]
        held[1, 0, 6] = 7
        held[2, 1, 6] = 0
        np.testing.assert_array_equal(
            unseen([np.array([7, 3, 6])], held), [True, False, False]
        )

    def test_exchange_objective(self):
        rng = np.random.default_rng(56)
        u, _ = np.linalg.qr(rng.normal(size=(12, 10)))
        ops = {"test": rng.normal(size=(12, 12))}
        before = residuals(u[:, :5], ops)
        space, trace = select((u, np.ones(10)), ops, 5)
        after = residuals(space[0], ops)
        self.assertGreater(len(trace["residuals"]), 1)
        self.assertAlmostEqual(after["relative"], trace["residuals"][-1])
        self.assertLess(after["relative"], before["relative"])
        self.assertGreaterEqual(after["incoming"], 0.9 * before["incoming"])

    def test_identity_projection(self):
        u = np.eye(6)
        t = np.arange(36).reshape(6, 6) ** 2
        held = np.array([[[1] * 7 + [2, 4, 0], [3] * 7 + [2, 5, 1]]])
        expected = credit(margins(contexts(u, held[:, :, :8]) @ t, u[held[:, :, 8]]))
        self.assertEqual(projected_scores(u, {"t": t}, held)["t"], expected[0])
        self.assertEqual(residuals(u, {"t": t})["relative"], 0)

    def test_write_depends_on_ending(self):
        seqs = [np.array([1, 2, 3]), np.array([4, 2, 5])]
        delta = writes(seqs, np.eye(6), np.array([[[1, 2], [4, 2]]]))
        np.testing.assert_allclose(delta[0, 0], -delta[0, 1])
        self.assertGreater(delta[0, 0, 3], 0)
