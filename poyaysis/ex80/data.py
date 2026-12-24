"""Separate streams for disagreement discovery, model selection and blind evaluation."""

import sys
import numpy as np

sys.path.insert(0, "../ex79")
from prepare import Daughter, draw, balanced, torch

if __name__ == "__main__":
    m = Daughter.load("../ex76")
    seen = set()
    for name, seed, n in [
        ("fit", 800, 768),
        ("select", 801, 96),
        ("test", 802, 192),
        ("stress", 803, 48),
    ]:
        if name == "stress":
            ids = balanced(seed, n)
        else:
            ids = torch.cat(
                [
                    draw(m, seed * 10 + i, min(96, n - i * 96))
                    for i in range((n + 95) // 96)
                ]
            )
        rows = set(map(tuple, ids.tolist()))
        assert not rows.intersection(seen)
        seen.update(rows)
        probs = torch.cat([m.forward(x).exp() for x in ids.split(32)])
        np.savez(
            "build/" + name + ".npz", ids=ids.numpy(), ref=probs.numpy().astype("f")
        )
        print(name, len(rows), flush=True)
