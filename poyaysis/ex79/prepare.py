"""Collect fixed prefixes from disjoint random streams and balanced probes."""

import sys
import torch
import numpy as np

sys.path.insert(0, "../ex76")
from daughter import Daughter, rms_norm

torch.set_num_threads(3)


def draw(m, seed, n):
    rng = torch.Generator().manual_seed(seed)
    ids = torch.zeros((n, 1), dtype=torch.long)
    for _ in range(63):
        logits = m.forward(ids)[:, -1]
        logits[:, 1] = -torch.inf
        token = torch.multinomial((logits / 0.85).softmax(1), 1, generator=rng)
        ids = torch.cat([ids, token], 1)
    return ids


def balanced(seed, n):
    return torch.tensor(
        np.random.default_rng(seed)
        .permutation(np.tile(np.arange(384), n // 6))
        .reshape(n, 64)
    )


if __name__ == "__main__":
    model = Daughter.load("../ex76")
    fit = torch.cat([draw(model, 790, 192), balanced(791, 96)])
    test = torch.cat([draw(model, 792, 48), balanced(793, 12)])
    assert not set(map(tuple, fit.tolist())) & set(map(tuple, test.tolist()))
    np.savez("build/data.npz", fit=fit.numpy(), test=test.numpy())
