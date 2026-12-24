import subprocess
from pathlib import Path
import unittest
import numpy as np
import json


def replay(rows, *args):
    data = b"".join(bytes([len(row)]) + row.astype("<u2").tobytes() for row in rows)
    return np.frombuffer(
        subprocess.check_output(["build/replay", *args], input=data), "<f8"
    ).reshape(-1, 384)


class Replay(unittest.TestCase):
    def test_all(self):
        test = np.load("build/data.npz")["test"]
        check = np.load("build/check.npz")
        actual = replay(test).reshape(60, 64, 384)
        reference = check["ref"]
        expected = check["expected"]
        print(
            "max",
            abs(actual - expected).max(),
            "positions",
            np.sum(abs(actual - expected).max(2) > 1e-10),
        )
        np.testing.assert_allclose(actual.sum(2), 1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            replay([test[0, :24]]), actual[0, :24], rtol=0, atol=1e-12
        )
        stats = dict(
            max_error=float(abs(actual - expected).max()),
            program_bytes=Path("build/program").stat().st_size,
        )
        hard = replay(test, "--hard").reshape(60, 64, 384)
        np.testing.assert_allclose(hard.sum(2), 1, rtol=0, atol=1e-12)
        fit = np.load("build/data.npz")["fit"]
        novel = np.zeros(test.shape, dtype=bool)
        for i in range(1, 65):
            known = {row[:i].tobytes() for row in fit}
            novel[:48, i - 1] = [row[:i].tobytes() not in known for row in test[:48]]
        for label, output in (("", actual), ("hard_", hard)):
            for name, subset in (
                ("poetry", slice(48)),
                ("balanced", slice(48, None)),
                ("novel", novel),
            ):
                p, q = output[subset], reference[subset]
                stats[label + name] = dict(
                    positions=p.size // 384,
                    agreement=float((p.argmax(-1) == q.argmax(-1)).mean()),
                    tv=float(np.abs(p - q).sum(-1).mean() / 2),
                )
        Path("replay.json").write_text(json.dumps(stats, indent=2) + "\n")
