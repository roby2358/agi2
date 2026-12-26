import unittest
from duet import torch, frames, PAIRS, ROLES, score, states, project, factors, Daughter


class Duet(unittest.TestCase):
    def test_matched(self):
        rows = list(frames("也"))
        self.assertEqual(len(rows), len(PAIRS) * len(ROLES) * 8)
        for (s, a, b), (t, c, d) in zip(rows[::2], rows[1::2]):
            self.assertEqual((a, b), (c, d))
            self.assertEqual(s[: a - 1] + "也" + s[a:], t)
            self.assertEqual(s[b - 1], "也")
            self.assertNotIn(s[a] + s[b], ["唱聽", "聽唱"])

    def test_reconstruction(self):
        m = Daughter.load("../ex76")
        ids = torch.tensor([m.encode(text) for text, _, _ in list(frames("又"))[::20]])
        h, _ = states(m, ids)
        l, r = factors(*project(m, h))
        c, s, f, _ = score(m, ids, h, l, r, ids.size(1) - 1)
        torch.testing.assert_close(
            c.sum(-1) + m.W["position.2"][ids.size(1) - 1, : ids.size(1)], s
        )
        p = m.forward(ids)[:, -1].exp()
        p[:, 1] = 0
        torch.testing.assert_close(f[2], p)
