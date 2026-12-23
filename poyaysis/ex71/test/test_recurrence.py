import json
import unittest
from recurrence import HERE, agreement, events, choose, match, np
from engine import Batch


class Recurrence(unittest.TestCase):
    def test_leave_one_story_out(self):
        rng = np.random.default_rng(71)
        z = rng.normal(size=(8, 3))
        w = rng.normal(size=(3, 5))
        y = rng.integers(0, 5, size=8)
        groups = {0: [0, 1, 2, 3], 1: [4, 5], 2: [6], 3: [7]}
        actual = agreement(z, y, w, groups)
        errors = np.eye(5)[y] - z @ w
        for local in groups.values():
            others = np.delete(errors, local, axis=0)
            for i in local:
                self.assertAlmostEqual(actual[i], (others @ errors[i]).mean())
        del groups[3]
        self.assertEqual(agreement(z, y, w, groups), {})

    def test_context_and_target_boundary(self):
        batch = Batch([(i, np.arange(16, dtype="i")) for i in range(4)])
        z = np.zeros((len(batch.y), 1))
        entries = events(
            batch,
            [(i, 0, 0, int(start)) for i, start in enumerate(batch.start)],
            z,
            np.zeros((1, 16)),
        )
        self.assertEqual(len(entries), 56)
        self.assertTrue(all(r["support"] == 3 and r["score"] == 1 for r in entries))
        self.assertEqual(entries[-1]["key"], [13, 14])
        self.assertEqual(entries[-1]["answer"], 15)

    def test_unique_windows_and_matched_alternatives(self):
        rng = np.random.default_rng(71)
        choices = [
            {"score": v, "window": j, "key": [k, 0], "support": s, "quarter": 0}
            for j, k, s, v in [
                (0, 0, 4, 4),
                (0, 1, 4, 3),
                (1, 2, 6, 2),
                (2, 3, 4, 1),
                (3, 4, 5, 1),
            ]
        ]
        selected = choose(choices, [], rng)
        self.assertEqual([a["window"] for a in selected], [0, 1])
        matched = match(choices, selected, rng)
        self.assertEqual([a["window"] for a in matched], [2, 3])

    def test_splits(self):
        split = json.loads((HERE / "splits.json").read_text())
        old = json.loads((HERE.parent / "ex70/splits.json").read_text())
        self.assertEqual(
            len(set(split["train"] + split["test"] + old["train"] + old["test"])), 11000
        )

    def test_saved_inference(self):
        from itertools import islice
        from online import indexed_stream, scores
        from ex71.repl import load, DEMO
        from ex70.repl import predict

        batch = Batch(list(islice(indexed_stream(710, HERE), 5000, 5005)))
        model = load(DEMO)
        heads, _, w = model
        z = batch.features(heads)
        for start, (_, ids) in zip(batch.start, batch.rows):
            for j in (0, 1, 2, 4, 15, 16, 27):
                np.testing.assert_allclose(
                    predict(model, ids[: j + 1]), z[start + j] @ w, atol=1e-7
                )
        with np.load(HERE / "paired.npz") as f:
            np.testing.assert_allclose(
                np.add.reduceat(scores(z, batch.y, w), batch.start, axis=0),
                f[DEMO][:5, :4],
            )
