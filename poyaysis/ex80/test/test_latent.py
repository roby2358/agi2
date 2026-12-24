import unittest

from latent import (
    CUE,
    READS,
    THEMES,
    Daughter,
    N,
    contexts,
    finish,
    hidden,
    project,
    torch,
)


class Latent(unittest.TestCase):
    def test_unedited_odds_and_exclusion(self):
        m = Daughter.load("../ex76")
        cues = torch.tensor([m.encode(s) for s in THEMES])
        self.assertEqual(len(set(cues.flatten().tolist())), 4 * N)
        ids = contexts(m, 3, 8195)
        self.assertFalse(torch.isin(ids, cues).any())
        x = hidden(m, ids, cues[:, 0])
        rows = ids[:, None].expand(-1, N, -1).clone()
        rows[:, :, CUE] = cues[:, 0]
        full = m.forward(rows.flatten(0, 1)).reshape(3, N, 21, -1)
        for at in READS:
            z = finish(m, x, at, torch.zeros_like(x[:, :, at]), cues[:, 1])
            actual = full[:, :, at][:, :, cues[:, 1]]
            torch.testing.assert_close(z - z[..., :1], actual - actual[..., :1])

    def test_projection_removes_only_one_axis(self):
        d = torch.tensor([[1.0, 2.0, 3.0]])
        x = torch.tensor([[[1.0, 0.0, 1.0]]])
        p = project(x, d)
        torch.testing.assert_close(((x - p) * d).sum(), torch.tensor(0.0))
        torch.testing.assert_close(project(p, d), p)
