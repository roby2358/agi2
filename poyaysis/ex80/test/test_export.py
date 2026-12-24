"""Regression check for the standalone discrete pointer's 16-group input."""

import json
import unittest
from pathlib import Path

import numpy as np

from exceptions import abstract, exact, restore
from pointer import (
    Daughter,
    alternatives,
    combine,
    compile_pointer,
    hidden_from_tables,
    torch,
)


class ExportTest(unittest.TestCase):
    @unittest.skipUnless(
        Path("build/groups16.json").exists() and Path("build/traces").exists(),
        "run just cc-export-groups and just cc-trace",
    )
    def test_discrete_reference(self):
        m = Daughter.load("../ex76")
        g = json.loads(Path("build/groups16.json").read_text())["frequency"]
        labels = np.array(g["labels"])
        truth = exact(m)
        tables = restore(
            truth,
            abstract(truth, labels)[0],
            [np.array(g["pairs"]), np.array(g["characters"])],
            (2048, 32),
        )
        program = compile_pointer(
            m, torch.tensor(np.load("build/fit.npz")["ids"]), labels
        )
        ids = torch.tensor([m.encode(("~我愛你，你愛我。我愛" * 12)[:64])])
        scores = next(
            s
            for name, s in alternatives(m, ids.numpy(), labels, program)
            if name == "extended"
        )
        h = hidden_from_tables(m, ids, tables)
        expected = (
            combine(ids, h @ m.unembed.T + m.W["bias"][:64], scores)[0].log().numpy()
        )
        np.testing.assert_allclose(
            expected[0, [0, 10, 63], 3:5],
            [
                [-2.8267636086937236, -3.5657495184367827],
                [-2.250553333100509, -0.2336188089085002],
                [-0.8311742303382801, -1.8930148092343093],
            ],
            atol=1e-10,
            rtol=0,
        )
