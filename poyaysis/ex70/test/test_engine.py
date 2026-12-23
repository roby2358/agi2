import unittest
import engine as e
import sys

sys.path.insert(0, str(e.HERE.parent / "ex67"))
from engine import np
from ex67.check_heads import direct


class Engine(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(70)
        self.batch = e.Batch([(i, self.rng.integers(0, 2048, 85)) for i in range(3)])
        self.heads, _ = e.propose(
            self.batch, [], self.rng.random(len(self.batch.y)), "uniform", 70, 1
        )

    def test_features(self):
        for specs in (self.heads, e.randomized(self.heads, 70)):
            z = self.batch.features(specs)[:, e.BASE :]
            for j, h in enumerate(specs):
                for start, (_, ids) in zip(self.batch.start, self.batch.rows):
                    for i in (0, 1, 2, 3, 4, 14, 15, 16, 18, 81):
                        self.assertAlmostEqual(
                            z[start + i, j], direct(e.X, ids[: i + 1], h), places=7
                        )

    def test_novelty(self):
        windows = np.array([h["source"] for h in self.heads])
        h = self.heads[0]
        u = e.X[h["source"]].T @ np.array(h["coef"])
        values, rank = e.novelty(windows, [h, h], 1)
        self.assertEqual(rank, u.shape[1])
        np.testing.assert_allclose(
            values,
            1
            - np.mean(
                np.sum(
                    (
                        (
                            e.X[windows]
                            / np.linalg.norm(e.X[windows], axis=2, keepdims=True)
                        )
                        @ u
                    )
                    ** 2,
                    axis=2,
                ),
                axis=1,
            ),
            atol=1e-7,
        )

    def test_selection(self):
        z = self.rng.normal(size=(300, e.BASE + 14))
        z[:, 0] = 1
        y = self.rng.integers(0, 60, len(z))
        tr = e.moments(z[:200], y[:200])
        va = e.moments(z[200:], y[200:])
        for size in (0, 12):
            picks, initial, best, _ = e.select(tr, va, size, 2)
            for ix, value in [(picks, best), (list(range(size)), initial)]:
                a = z[:, list(range(e.BASE)) + [j + e.BASE for j in ix]]
                w = e.solve(e.moments(a[:200], y[:200]))
                pred = a[200:] @ w
                pred[np.arange(100), y[200:]] -= 1
                truth = (pred**2).sum(axis=1)
                self.assertAlmostEqual(value, truth.mean())
                np.testing.assert_allclose(e.errors(a[200:], y[200:], w), truth)

    def test_saved_model(self):
        from ex70.repl import load, predict

        model = load("predictive_700")
        heads, _, w = model
        z = self.batch.features(heads)
        for start, (_, ids) in zip(self.batch.start, self.batch.rows):
            for j in (0, 1, 2, 14, 16, 31, 67):
                np.testing.assert_allclose(
                    predict(model, ids[: j + 1]), z[start + j] @ w, atol=1e-7
                )

    def test_story_replay(self):
        from online import stream, scores
        from itertools import islice
        from ex70.repl import load

        data = stream(700)
        heads, _, w = load("predictive_700")
        batch = e.Batch(list(islice(data, 5000, 5005)))
        stats = scores(batch.features(heads), batch.y, w)
        with np.load(e.HERE / "paired.npz") as pairs:
            np.testing.assert_allclose(
                np.add.reduceat(stats, batch.start, axis=0),
                pairs["predictive_700"][:5, :4],
            )
