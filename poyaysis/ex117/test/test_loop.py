import unittest
import numpy as np

from loop import (
    BUDGET,
    SPAN,
    GAIN,
    SEEDS,
    ZERO,
    TOL,
    TARGETS,
    Writer,
    attention,
    blocked_by_history,
    controller,
    difference,
    project,
    read,
)
from study import audit, AUDIT


class LoopTest(unittest.TestCase):
    def test_attention(self):
        value, weights = attention(
            np.array([np.log(3)]), np.array([[1], [0]]), np.eye(2), 1000.0
        )
        np.testing.assert_allclose(value, [0.75, 0.25])
        np.testing.assert_allclose(weights, value)

    def test_displacement(self):
        rng = np.random.default_rng(3)
        for goal in (0, 1):
            before, after = rng.random((2, 2))
            delta = project(before, goal)
            actual = difference(after, before)
            np.testing.assert_allclose(delta, TARGETS[goal] - before)
            np.testing.assert_allclose(difference(actual, delta), after - TARGETS[goal])

    def test_threshold(self):
        for err in (0.0, TOL, 0.5):
            r = np.array([err, 0.0])
            update, weights = controller(r)
            self.assertEqual(weights.argmax(), int(err > TOL))
            np.testing.assert_allclose(update, r * weights[1])

    def test_old_evidence(self):
        history = np.zeros((20, 2))
        history[-1, 0] = 1.0
        self.assertTrue(blocked_by_history(history, 1))
        self.assertFalse(blocked_by_history(history, 0))
        after = read(np.vstack((history, np.zeros((SPAN, 2)))))
        self.assertGreater(after[0], TOL)
        np.testing.assert_allclose(
            after, read(np.vstack((history[-4:], np.zeros((SPAN, 2)))))
        )

    def test_audit(self):
        self.assertFalse(set.union(*SEEDS) & set.union(*AUDIT))
        self.assertEqual(audit(["lake", "pie"], 0), "both")
        self.assertEqual(audit(["lake"], 1), "opposite")
        self.assertEqual(audit(["lake"], 0), "requested")
        self.assertEqual(audit(["quiet"], 1), "silent")

    def test_replay_and_mask(self):
        model = Writer(
            [
                (
                    "water sea ocean river swim pond . food eat hungry dinner cake pie ."
                ).split()
            ]
            * 12
        )
        x = model.encode(["pond", "pie"])
        draws = np.random.default_rng(117).random((BUDGET, SPAN))
        best, attempts = model.run(x, 0, draws, GAIN, True, ZERO)
        self.assertEqual(len(x), 2)
        self.assertEqual(best.error, min(a.error for a in attempts))
        self.assertEqual(model.run(x, 0, draws, GAIN, True, ZERO)[0].words, best.words)
        for a in attempts:
            self.assertEqual(len(a.words), SPAN)
            self.assertFalse({model.terms[i] for i in a.words} & set.union(*SEEDS))
            np.testing.assert_allclose(a.residual, a.after - TARGETS[0], atol=1e-12)
