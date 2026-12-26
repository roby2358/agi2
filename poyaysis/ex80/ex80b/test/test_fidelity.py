import unittest
import numpy as np
from engine import NAMES, Engine
from fidelity import cuegrid
from semantic import Daughter, torch, trace, PAIRS, CUE
from descriptor_alignment import rotations
from latent import first
from selection import prompts


class Fidelity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = Daughter.load("../ex76")
        cls.ids = cuegrid(cls.m, 5)

    def test_checkpoint(self):
        sim = Engine("exact")
        x = torch.tensor(self.ids)
        lp, h = sim.forward(self.ids)
        np.testing.assert_allclose(lp, self.m.forward(x).numpy(), atol=2e-12, rtol=0)
        np.testing.assert_allclose(
            h, trace(self.m, self.m.embed[x], None).numpy(), atol=2e-12, rtol=0
        )
        state, _ = sim.patch(self.ids, None)
        np.testing.assert_allclose(
            state, first(self.m, x)[:, -1].numpy(), atol=2e-12, rtol=0
        )

    def test_rotated_readout(self):
        sim = Engine("exact")
        x = self.ids.copy()
        x[:, CUE] = self.m.id["琴"]
        target = self.m.encode("音弦歌枝葉木")
        original = self.m.embed, self.m.unembed
        try:
            variants = list(rotations(self.m))
            self.m.embed, self.m.unembed = variants[2][0], variants[5][1]
            sim.embeddings(self.m.embed.numpy())
            lp, h = sim.forward(x)
            z = lp[:, :, target] + h @ (self.m.unembed - original[1])[target].numpy().T
            expected = self.m.forward(torch.tensor(x)).numpy()[:, :, target]
            np.testing.assert_allclose(
                z - z[:, :, :1], expected - expected[:, :, :1], atol=1e-11
            )
        finally:
            self.m.embed, self.m.unembed = original
            sim.embeddings(original[0].numpy())

    def test_intervention_and_rollout(self):
        noise = np.random.default_rng(10).gumbel(size=(len(self.ids), 4, 384))
        for name in NAMES:
            sim = Engine(name)
            p = sim.forward(self.ids)[0][:, -1]
            _, untouched = sim.patch(self.ids, np.zeros((len(self.ids), 128)))
            np.testing.assert_allclose(untouched, p, atol=1e-12, rtol=0)
            seq = sim.generate(self.ids, noise)
            for j in range(4):
                scores = (
                    sim.forward(np.column_stack([self.ids, seq[:, :j]]))[0][:, -1]
                    / 0.85
                    + noise[:, j]
                )
                scores[:, 1] = -np.inf
                np.testing.assert_array_equal(scores.argmax(1), seq[:, j])

    def test_unseen(self):
        for a, b in PAIRS:
            targets = set(self.m.encode(a[3] + b[3]))
            for _, ids in prompts(self.m, self.ids, a, b):
                self.assertFalse(set(ids.ravel()) & targets)

    def test_all_associations_against_torch(self):
        from fidelity import association, ROOT
        import json

        m = self.m

        class Checkpoint:
            def forward(self, ids):
                return m.forward(torch.tensor(ids)).numpy(), None

        expected = association(m, Checkpoint())
        result = json.loads((ROOT / "results.json").read_text())["exact"]["association"]
        for metric in expected:
            np.testing.assert_allclose(
                result[metric]["by_group"],
                expected[metric]["by_group"],
                atol=2e-12,
                rtol=0,
            )

    def test_residual_edit(self):
        m = self.m
        ids = torch.tensor(self.ids)
        x = first(m, ids)
        delta = (
            torch.randn(
                5, 128, generator=torch.Generator().manual_seed(12), dtype=x.dtype
            )
            * 0.1
        )
        targets = m.encode("音弦歌枝葉木")
        _, lp = Engine("exact").patch(self.ids, delta.numpy())
        from semantic import rms_norm, update

        x[:, -1] += delta
        h = rms_norm(x)
        y = x[:, -1] + sum(update(m, h, 1, i)[:, -1] for i in range(2))
        y = (
            y
            + (rms_norm(y) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T
        )
        z = (rms_norm(y) @ m.unembed[targets].T + m.W["bias"][21, targets]).numpy()
        got = lp[:, targets]
        np.testing.assert_allclose(got - got[:, :1], z - z[:, :1], atol=1e-11, rtol=0)
