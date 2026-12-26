import unittest
import numpy as np
from factory import (
    discover,
    phrases,
    frame,
    choose,
    unit,
    operator,
    transfer,
    removal,
    alternatives,
    donor_index,
)


class Factory(unittest.TestCase):
    def test_evidence(self):
        rows = list(phrases(["a b c, a d c", "a b c"]))
        reg, _ = discover(rows)
        self.assertIn(("a", "_", "c"), reg)
        self.assertNotIn(("c", "_"), reg)
        self.assertFalse(discover(rows[:2])[0])
        self.assertFalse(discover([rows[0], rows[-1]])[0])

    def test_frame_choice_cannot_see_answer(self):
        f = ("the", "_", "of", "the")
        reg = {f: (2, ["sail", "song"]), f[:-1]: (3, ["song", "shadow"])}
        for noun in ("sail", "rock"):
            self.assertEqual(choose(("the", noun, "of", "the"), 1, reg), f)

    def test_factored_intertwiner(self):
        rng = np.random.default_rng(170)
        seq = unit(rng.normal(size=(5, 48)))
        ys = unit(rng.normal(size=(4, 48)))
        for j in (0, 2, 4):
            tx = operator(seq)
            got = transfer(seq, j, ys)
            for y, row in zip(ys, got):
                other = seq.copy()
                other[j] = y
                ty = operator(other)
                u = unit(seq[j] - y)
                f = np.eye(48) - np.outer(u, u)
                np.testing.assert_allclose(f @ seq[j], f @ y, atol=1e-12)
                self.assertEqual(np.linalg.matrix_rank(f), 47)
                denom = np.linalg.norm(tx) + np.linalg.norm(ty)
                self.assertAlmostEqual(row[2], -np.linalg.norm(f @ tx - ty @ f) / denom)
                self.assertAlmostEqual(row[1], -np.linalg.norm(tx - ty) / denom)

    def test_transfer_and_removal(self):
        f = ("i", "hear", "the", "_")
        reg = {
            f: (3, ["rain", "wind"]),
            ("we", "see", "the", "_"): (2, ["rain", "sea"]),
        }
        self.assertEqual(set(alternatives(f, reg, donor_index(reg))), {"sea"})
        rows = removal(" ".join(f), reg)
        self.assertEqual([r["fillers"] for r in rows], [2, 2, 2, 3])
