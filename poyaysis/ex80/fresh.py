"""New prompts and independent shuffled stream for the head-role follow-up."""

import numpy as np

from data import Daughter, balanced, draw, torch


def generate(previous, poems, noise, seed):
    m = Daughter.load("../ex76")
    seen = set(map(tuple, draw(m, 8040, 96).tolist()))
    for split in ("fit", "select", "test", "stress", *previous):
        seen.update(map(tuple, np.load(f"build/{split}.npz")["ids"].tolist()))
    for name, tokens in [
        (poems, torch.cat([draw(m, seed + i, 96) for i in range(2)])),
        (noise, balanced(seed + 2, 48)),
    ]:
        rows = set(map(tuple, tokens.tolist()))
        assert len(rows) == len(tokens) and rows.isdisjoint(seen)
        seen.update(rows)
        ref = torch.cat([m.forward(d).exp() for d in tokens.split(32)])
        np.savez(f"build/{name}.npz", ids=tokens.numpy(), ref=ref.numpy())


if __name__ == "__main__":
    generate([], "fresh", "shuffled", 8050)
