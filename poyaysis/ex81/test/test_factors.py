import struct
import subprocess
import unittest

import numpy as np

from factors import LEVELS, compile_program, partition


class Factors(unittest.TestCase):
    def test_compiled_execution(self):
        rng = np.random.default_rng(81)
        w = rng.normal(size=(128, 128))
        w[0] = 0
        payload = bytearray()
        expected = []
        for level in LEVELS:
            for roles in (np.arange(128) % 3, np.zeros(128, dtype=int)):
                code, dense = compile_program(w, roles, level)
                x = rng.normal(size=128)
                payload.extend(struct.pack("<i", level) + code + x.tobytes())
                expected.append(dense @ x)
        actual = subprocess.check_output(["build/check"], input=payload)
        np.testing.assert_allclose(
            np.frombuffer(actual, "<f8").reshape(-1, 128), expected, rtol=0, atol=1e-11
        )

    def test_known_roles(self):
        acts = np.zeros((3, 2, 64, 128))
        for i in range(3):
            acts[i, 1, :, i::3] = i + 1
        np.testing.assert_array_equal(partition(acts), np.arange(128) % 3)
