import unittest

from intertwine84 import (
    D,
    Daughter,
    attention,
    compile_attention,
    covariance,
    disjoint,
    family_basis,
    final,
    lift,
    reduced_update,
    states,
    torch,
)


class Intertwiner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.m = Daughter.load("../ex76")
        cls.fit, cls.test = disjoint(cls.m)
        cls.x, _, cls.update = states(cls.m, cls.test[:8])

    def test_disjoint(self):
        self.assertEqual(
            set(self.fit.flatten().tolist()) & set(self.test.flatten().tolist()),
            set(self.m.encode("~，。")),
        )

    def test_checkpoint(self):
        ids = self.test[:8]
        p = final(self.m, ids, self.x, self.update)
        torch.testing.assert_close(p, self.m.forward(ids).exp(), rtol=0, atol=1e-12)

    def test_full_rank(self):
        u = torch.eye(D, dtype=self.x.dtype)
        b = torch.cat([u, u[:1] * 0])
        actual = reduced_update(self.x, compile_attention(self.m, u, b))
        torch.testing.assert_close(actual, self.update, rtol=0, atol=1e-12)

    def test_affine_compilation(self):
        mu, cov = covariance(self.x)
        for k in (3, 12, 21):
            u = family_basis(self.m)[:, :k]
            y = self.x @ u
            b = lift(mu, cov, u)
            restored = y @ b[:-1] + b[-1]
            torch.testing.assert_close(restored @ u, y, rtol=0, atol=1e-12)
            target = attention(self.m, restored, 1) @ u
            compiled = compile_attention(self.m, u, b)
            actual = reduced_update(y, compiled)
            torch.testing.assert_close(actual, target, rtol=0, atol=1e-12)
            torch.testing.assert_close(
                reduced_update(y[:, :7], compiled), actual[:, :7], rtol=0, atol=1e-12
            )

    def test_same_projection_different_update(self):
        u = family_basis(self.m)
        delta = self.x.roll(1, 0) - self.x
        other = self.x + delta - (delta @ u) @ u.T
        torch.testing.assert_close(other @ u, self.x @ u, rtol=0, atol=1e-12)
        change = (attention(self.m, other, 1) - self.update) @ u
        self.assertGreater(float(change.abs().max()), 1e-6)

    def test_saved_scores(self):
        import json
        from pathlib import Path

        saved = json.loads(Path("results.json").read_text())
        controls = json.loads(Path("controls.json").read_text())
        for corpus, methods in saved.items():
            self.assertAlmostEqual(methods["state"]["128"]["skill"], 1)
            self.assertAlmostEqual(methods["state"]["128"]["capture"], 1)
            for name, series in methods.items():
                for k, row in series.items():
                    self.assertLess(row["invariant"], 1e-10)
                    self.assertAlmostEqual(
                        row["capture"], controls[corpus][name][k]["capture"]
                    )
                    self.assertGreater(row["capture"], 0)
