"""Small invariants for the causal C replay and patched projections."""

import json
import unittest
import numpy as np
from core import (
    SIM,
    EMPTY,
    capture,
    configure,
    draw,
    first,
    generate,
    replay,
    sample,
    split_error,
)
from ex99a.study import restore
from ex99b.study import matrix, response


class Simulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g, cls.y, tokens = draw(9910, 2)
        cls.data = capture(tokens)
        cls.u = np.array(json.loads((SIM / "projection.json").read_text())["basis"]).T

    def test_coupled_first(self):
        full = generate(self.g, 1, EMPTY)
        np.testing.assert_array_equal(self.y, sample(self.data["ref"], self.g))
        np.testing.assert_array_equal(
            first(self.y != full), first(self.y != sample(self.data["full"], self.g))
        )
        changed = replay(self.data, self.data["rounded"], False)
        rec = generate(self.g, 2, EMPTY)
        np.testing.assert_array_equal(
            first(self.y != rec), first(self.y != sample(changed, self.g))
        )

    def test_replay(self):
        for flag in [True, False]:
            actual = replay(self.data, self.data["clean"], flag)
            np.testing.assert_allclose(actual, self.data["ref"], atol=1e-12)
        patched = self.data["clean"].copy()
        patched[:, 3] = 0
        edited = replay(self.data, patched, True)
        np.testing.assert_allclose(edited[:, 4:], self.data["ref"][:, 4:], atol=1e-12)

    def test_components(self):
        parts = split_error(self.data, self.u)
        np.testing.assert_allclose(
            self.data["clean"] - self.data["rounded"], sum(parts.values()), atol=1e-12
        )
        np.testing.assert_allclose(parts["discarded"] @ self.u, 0, atol=1e-12)
        np.testing.assert_allclose(
            parts["rounding"] @ self.u @ self.u.T, parts["rounding"], atol=1e-12
        )
        np.testing.assert_allclose(
            restore(self.data, np.eye(128)), self.data["clean"], atol=1e-12
        )

    def test_recompile_original(self):
        projection = json.loads((SIM / "projection.json").read_text())
        configure(
            self.u, np.array(projection["offset"]), np.array(projection["restore"])
        )
        result = capture(self.data["tokens"])
        for key in ["full", "rounded", "floating"]:
            np.testing.assert_allclose(result[key], self.data[key], atol=1e-12)

    def test_residual_tv(self):
        diff = self.data["ref"] - self.data["full"]
        y = response(diff)
        np.testing.assert_allclose(y[:, :-1], matrix(diff))
        np.testing.assert_allclose(y[:, -1], np.abs(matrix(diff)).sum(1) / 2)
