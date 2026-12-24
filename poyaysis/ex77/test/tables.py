"""Reconstruct the exhaustive score relation independently with PyTorch."""

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, "../ex76")
from daughter import Daughter, rms_norm


class Tables(unittest.TestCase):
    def test_scores(self):
        torch.set_num_threads(1)
        model = Daughter.load("../ex76")
        h = rms_norm(model.embed)
        # layout.h, x86-64. Wire has 57 bytes of fields plus one alignment byte.
        offset = 384 * 128 * (8 + 58) + (128 * 384 + 3 * 128 * 128) * 8
        stats = []
        for head in range(2):
            prefix = f"layers.0.heads.{head}."
            q, k, v = [h @ model.W[prefix + suffix].T for suffix in "qkv"]
            raw = np.memmap(
                "build/circuit",
                dtype="<f8",
                mode="r",
                offset=offset,
                shape=(384, 385, 384),
            )
            offset += raw.nbytes
            value = np.memmap(
                "build/circuit", dtype="<f8", mode="r", offset=offset, shape=(384, 128)
            )
            offset += value.nbytes
            np.testing.assert_allclose(value, v.numpy(), rtol=0, atol=1e-12)
            left = torch.nn.functional.pad(q[:, :64] @ k[:, :64].T, (0, 1))
            right = q[:, 64:] @ k[:, 64:].T
            worst = 0
            for a in range(384):
                expected = (left[a, :, None] + right[a, None, :]) / math.sqrt(128)
                worst = max(worst, float(np.abs(expected.numpy() - raw[a]).max()))
            self.assertLess(worst, 1e-12)
            anchor = model.id["月"]
            self.assertEqual(anchor, 15)
            probes = [
                raw[:, anchor, anchor],
                raw[anchor, :384, anchor],
                raw[anchor, anchor, :],
            ]
            counts = [len(np.unique(p)) for p in probes]
            self.assertEqual(counts, [384] * 3)
            # Softmax can erase a constant shift of every logit. Check actual
            # routed attention to position 2 on four-character witnesses too.
            gaps = []
            for slot in (3, 1, 2):
                ids = torch.tensor([model.encode("~月月月")]*384)
                ids[:, slot] = torch.arange(384)
                cache = {}
                model.forward(ids, cache)
                mass = cache[prefix[:-1]][:, 3, 2]
                gap = float(torch.diff(mass.sort().values).min())
                self.assertGreater(gap, 0)
                gaps.append(gap)
            stats.append(
                dict(
                    head=head,
                    entries=raw.size,
                    max_error=worst,
                    distinct=counts,
                    attention_min_gaps=gaps,
                    min_gaps=[float(np.diff(np.sort(p)).min()) for p in probes],
                )
            )
            print(stats[-1])
        Path("tables.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    unittest.main()
