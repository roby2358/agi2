import unittest

from study import (
    CUE,
    Daughter,
    backgrounds,
    evaluate,
    gaps,
    groups,
    intervene,
    masks,
    np,
    states,
    torch,
)


class SoundEdit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.m = Daughter.load("../../ex76")
        cls.pair = cls.m.encode("草木")
        cls.base = backgrounds(cls.m)

    def test_cross(self):
        a, b = self.pair
        self.assertIn((a, b), groups(self.m))
        ids, x = intervene(self.m, self.base[:1], self.pair)
        self.assertEqual(ids[:, CUE].tolist(), [a, a, b, b])
        torch.testing.assert_close(x[[0, 3]], self.m.embed[ids[[0, 3]]])
        torch.testing.assert_close(x[1, CUE] - x[0, CUE], x[3, CUE] - x[2, CUE])
        self.assertTrue(torch.equal(x[:, :CUE], self.m.embed[ids[:, :CUE]]))

    def test_absent_odds(self):
        m = self.m
        rows = self.base.copy()
        rows[:, CUE] = self.pair[0]
        mask = masks(rows, self.pair)
        ok = mask.any(2).all(1)
        rows, mask = rows[ok][:3], torch.tensor(mask[ok][:3])
        ids, x = intervene(m, rows, self.pair)
        for i, row in enumerate(ids):
            self.assertFalse(mask[i // 4, :, row].any())
        # Natural diagonal cells must agree with the original log odds.
        z = states(m, x)[:, CUE:] @ m.unembed.T + m.W["bias"][CUE : rows.shape[1]]
        natural = torch.arange(len(ids)) % 4
        keep = (natural == 0) | (natural == 3)
        ref = m.forward(ids[keep])[:, CUE:]
        for j in range(len(ref)):

            def odds(scores):
                a, b = mask[j // 2]
                return scores[:, a].logsumexp(-1) - scores[:, b].logsumexp(-1)

            torch.testing.assert_close(
                odds(ref[j]), odds(z[keep][j]), atol=1e-12, rtol=0
            )

    def test_reverse(self):
        a, b = self.pair
        left = evaluate(self.m, self.base, [a, b], False)
        right = evaluate(self.m, self.base, [b, a], False)
        np.testing.assert_allclose(left["full"], right["full"], atol=1e-12)

    def test_direction(self):
        logits = torch.zeros((4, 3, 2))
        logits[::2, :, 0] = 1
        mask = torch.eye(2, dtype=torch.bool)[None]
        np.testing.assert_allclose(gaps(logits, mask), 1)
