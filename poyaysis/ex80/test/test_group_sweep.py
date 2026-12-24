"""Cross-check the cached curves at selected cuts on all ex80 sequences."""

import json
import unittest
from pathlib import Path

import numpy as np

from group_sweep import (
    Daughter,
    abstract,
    cuts,
    exact,
    frequency,
    hierarchy,
    predict,
    profiles,
    torch,
)


class Sweep(unittest.TestCase):
    def test_cache(self):
        data = json.loads(Path("group_sweep.json").read_text())
        m = Daughter.load("../ex76")
        truth = exact(m)
        x = profiles(truth)
        count = frequency(np.load("build/fit.npz")["ids"])[1]
        ids = torch.tensor(
            np.concatenate(
                [np.load(f"build/{s}.npz")["ids"] for s in ("test", "stress")]
            )
        )
        ref = m.forward(ids).argmax(2).numpy()
        for name, weight in [("frequency", count + 1), ("uniform", np.ones(384))]:
            run = data["runs"][name]
            rows = run["rows"]
            self.assertEqual([r[0] for r in rows], list(range(2, 385)))
            self.assertEqual(rows[-1][2], [data["sizes"]] * 7)
            tree = list(hierarchy(x, weight))
            np.testing.assert_allclose(tree, run["tree"])
            for labels in cuts(tree):
                k = labels.max() + 1
                if k not in (41, 64, 96):
                    continue
                base, (pairs, _) = abstract(truth, labels)
                hit = predict(m, ids, base).argmax(1).reshape(ref.shape) == ref
                self.assertEqual(rows[k - 2][1], 4 * pairs + 256 * k)
                self.assertEqual(
                    rows[k - 2][2][0], [hit[:32].sum(), hit[192:204].sum()]
                )
                print(name, k, hit[:192].mean(), hit[192:].mean())
