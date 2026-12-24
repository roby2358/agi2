import unittest
import subprocess
import numpy as np
from pathlib import Path
from refine import data
from sweep import run


class Checks(unittest.TestCase):
    def test_unchanged_baseline(self):
        ids, x, p, q = data("select", (1, 1, 1))
        raw = b"".join(
            bytes([64]) + s.astype("<u2").tobytes() for s in ids.reshape(-1, 64)[:3]
        )
        expected = np.frombuffer(
            subprocess.check_output(
                ["build/replay", "--hard"], input=raw, cwd="../ex79"
            ),
            "<f8",
        ).reshape(-1, 384)
        np.testing.assert_array_equal(expected, p[: len(expected)])

    def test_control_prefix(self):
        ids = np.load("build/select.npz")["ids"][:1]
        for setting in [(3, 1), (12, 16), (24, 16777216)]:
            p = run(setting, ids)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(run(setting, ids[:, :24]), p[:24])

    def test_split(self):
        seen = set()
        for name in ("fit", "select", "test", "stress"):
            ids = np.load(f"build/{name}.npz")["ids"]
            rows = set(map(tuple, ids.tolist()))
            self.assertFalse(rows & seen)
            seen.update(rows)

    def test_head_routing(self):
        from refine import trace
        from specialize import ADAPTIVE, FIXED, CHANNELS

        ids = np.load("build/select.npz")["ids"][:4]
        p = lambda setting: trace(ids, setting)[2]
        np.testing.assert_array_equal(p(FIXED), p(FIXED + [0]))
        np.testing.assert_array_equal(p([256, 1, 1]), p(FIXED + [1]))
        np.testing.assert_array_equal(p(ADAPTIVE), p(CHANNELS))
        self.assertFalse(np.array_equal(p(FIXED), p(ADAPTIVE)))
        changed = ids.copy()
        changed[:, 32:] = 0
        for setting in (FIXED, CHANNELS):
            for a, b in zip(trace(ids, setting), trace(changed, setting)):
                np.testing.assert_array_equal(
                    a.reshape(4, 64, -1)[:, :32], b.reshape(4, 64, -1)[:, :32]
                )
