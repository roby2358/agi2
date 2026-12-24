"""Compare all log probabilities with both previous implementations."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

sys.path.insert(0, "../ex76")
from daughter import Daughter


class Replay(unittest.TestCase):
    def test_all(self):
        torch.set_num_threads(1)
        m = Daughter.load("../ex76")
        vocab = "".join(m.vocab)
        cases = [
            "~",
            "~今夜的月",
            "~我愛你，你愛我。我愛",
            "~春風來，秋雨來。秋",
            "ABC🙂\n月",
            "月" * 128,
            vocab[:128],
            vocab[128:256],
            vocab[256:],
            vocab[:129],
            vocab[:193],
            vocab,
        ]
        results = []
        for text in cases:
            ids = []
            for token in m.encode(text):
                ids = m._push(ids, token)
            payload = (
                bytes([len(ids)])
                + torch.tensor(ids, dtype=torch.int16).numpy().tobytes()
            )

            def read(buf):
                return torch.frombuffer(bytearray(buf), dtype=torch.float64).reshape(
                    -1, 384
                )

            actual = read(subprocess.check_output(["build/logic"], input=payload))
            original = read(
                subprocess.check_output(["../ex76/build/daughter", "--check", text])
            )
            ref = m.forward(torch.tensor([ids]))[0]
            for expected in (original, ref):
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
            row = dict(
                length=len(text),
                positions=len(ids),
                vs_c=(actual - original).abs().max().item(),
                vs_torch=(actual - ref).abs().max().item(),
                same=(actual == original).sum().item(),
                changed_top1=(actual.argmax(1) != ref.argmax(1)).sum().item(),
            )
            results.append(row)
            print(row, flush=True)
        Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
