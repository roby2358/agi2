"""Expand the compact artifact into a dense PyTorch attention and ReLU block."""

import numpy as np
import torch
from torch import nn

from heads import DIM, HERE, MARGIN, WIDTH, Reader


@torch.no_grad()
def verify():
    torch.set_num_threads(2)
    reader = Reader()
    attention = nn.MultiheadAttention(WIDTH, 12, bias=False, batch_first=True)
    first = nn.Linear(WIDTH, 3072)
    second = nn.Linear(3072, WIDTH, bias=False)
    for module in (attention, first, second):
        for param in module.parameters():
            param.zero_()
    query, key, value = attention.in_proj_weight.chunk(3)
    for lag, rotation in enumerate(reader.query):
        slot = slice(lag * DIM, (lag + 1) * DIM)
        query[slot, 64:128] = torch.tensor(rotation.T) * 12
        key[slot, 64:128] = torch.eye(DIM)
        value[slot, :64] = torch.eye(DIM)
    attention.out_proj.weight[128:320, :192] = torch.eye(192)
    units = len(reader.labels)
    first.weight[:units, 128:320] = torch.tensor(reader.keys)
    first.bias[:units] = torch.tensor(MARGIN - reader.lengths)
    second.weight[320:448, :units] = torch.tensor(reader.values.T) / MARGIN

    examples = (HERE / "example.txt").read_text().splitlines()
    text = " ".join(line for line in examples if not line.startswith("/"))
    pieces = reader.tokenizer.encode(text).ids
    ids = (pieces * (1024 // len(pieces) + 1))[:1024]
    x = torch.tensor(reader.embedding[ids])
    x[:, 64:128] = torch.tensor(reader.positions)
    mask = torch.ones(1024, 1024, dtype=torch.bool).triu(1)
    y = x + attention(x, x, x, attn_mask=mask, need_weights=False)[0]
    dense = y + second(first(y).relu())
    compact = reader.forward(ids, np.arange(1024))
    _, compact[:, 320:448] = reader.decode(compact)
    error = np.max(abs(compact - dense.numpy()))
    print("Maximum residual difference:", error)
    assert error < 0.0001
    for lag, rotation in enumerate(reader.query):
        np.testing.assert_allclose(
            reader.positions[lag:] @ rotation, reader.positions[: 1024 - lag], atol=1e-6
        )


if __name__ == "__main__":
    verify()
