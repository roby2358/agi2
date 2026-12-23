"""Analytical byte transformer. All coefficients are persistent frozen buffers."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH, PAD, READ = 128, 128, 129
SCHEMA = {"color": ("red", "blue"), "shape": ("circle", "square", "triangle")}
VALUES = SCHEMA["color"] + SCHEMA["shape"]
WORDS = tuple(SCHEMA) + VALUES
Q1 = {"group_by": "color", "where_field": "shape", "equals": "circle"}


def frame(raw):
    lines = raw.removesuffix(b"\n").split(b"\n")
    if not 1 <= len(lines) <= 64 or any(
        not 1 <= len(line) <= WIDTH or not line.isascii() for line in lines
    ):
        raise ValueError("Expected 1–64 ASCII records of 1–128 bytes")
    return torch.tensor(
        [list(line.ljust(WIDTH, bytes([PAD]))) + [READ] for line in lines]
    )


def positional_heads(dtype):
    # One-dimensional dot products. A fixed relative position bias favors
    # i+d, with the read token acting as the out-of-bounds sentinel.
    positions = torch.arange(WIDTH + 1)
    offsets = torch.arange(1, 10)
    targets = (positions[:-1, None] + offsets).clamp_max(WIDTH)
    bias = 32.0 * (targets[:, :, None] == positions).to(dtype)
    causal = torch.zeros(WIDTH, WIDTH, dtype=dtype).masked_fill(
        positions[None, :-1] > positions[:-1, None], -torch.inf
    )
    return bias.flatten(0, 1), causal


def dictionary(dtype):
    alphabet = sorted(set('"' + "".join(WORDS)))
    embedding = torch.zeros(READ + 1, len(alphabet), dtype=dtype)
    for i, c in enumerate(alphabet):
        embedding[ord(c), i] = 1
    # Each row checks a complete quoted word across ten character slots.
    weights = torch.zeros(len(WORDS), 10, len(alphabet), dtype=dtype)
    for row, word in enumerate(WORDS):
        for offset, c in enumerate('"' + word + '"'):
            weights[row, offset, alphabet.index(c)] = 1
    return (
        embedding,
        weights.flatten(1),
        torch.tensor([len(w) + 2 for w in WORDS], dtype=dtype),
    )


def binary(score):
    return F.relu(2 * score - 0.5) - F.relu(2 * score - 1.5)


class Encoder(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        table, weights, lengths = dictionary(dtype)
        offsets, causal = positional_heads(dtype)
        self.register_buffer("table", table)
        self.register_buffer("words", weights)
        self.register_buffer("lengths", lengths)
        self.register_buffer("offset_bias", offsets)
        self.register_buffer("causal", causal)
        self.register_buffer("ones", torch.ones(WIDTH + 1, 1, dtype=dtype))
        self.register_buffer("first", torch.eye(1, WIDTH, dtype=dtype).T)
        ranks = [[4 * k + 1] * 2 + [4 * k + 3] * 5 for k in range(4)]
        self.register_buffer("ranks", torch.tensor(ranks, dtype=dtype))
        self.register_buffer(
            "key_for_value", torch.tensor([[1, 0]] * 2 + [[0, 1]] * 3, dtype=dtype)
        )

    def literals(self, x):
        logits = self.ones[:1] @ self.ones.T + self.offset_bias
        following = logits.softmax(-1) @ x
        window = torch.cat(
            (x[:, :WIDTH], following.unflatten(1, (WIDTH, 9)).flatten(2)), dim=2
        )
        return binary(F.linear(window, self.words) - self.lengths + 1)

    def ordinals(self, ids):
        x = F.embedding(ids, self.table)
        # Quote is alphabet column zero. The first-position marker averages to 1/n.
        signals = torch.cat(
            (x[:, :WIDTH, :1], self.first.expand(x.size(0), -1, -1)), dim=-1
        )
        prefix = (self.ones[:-1] @ self.ones[:-1].T + self.causal).softmax(-1) @ signals
        delta = prefix[:, :, None, :1] - prefix[:, :, None, 1:] * self.ranks
        distance = F.relu(delta) + F.relu(-delta)
        matches = binary(self.literals(x)[:, :, None, :] - 256 * distance)
        # Readout attends over exactly 128 slots including padding.
        read = (self.ones[-1:] @ self.ones[:-1].T).softmax(-1)
        return (WIDTH * (read @ matches.flatten(2))).reshape(-1, 4, 7)

    def forward(self, ids):
        slots = self.ordinals(ids)
        keys = F.linear(slots[:, :, :2], self.key_for_value)
        bound = F.relu(keys + slots[:, :, 2:] - 1)
        return (self.ones[:1] @ self.ones[:4].T @ bound).squeeze(1)


class Query(nn.Module):
    def __init__(self, spec, dtype):
        super().__init__()
        if (
            not isinstance(spec, dict)
            or set(spec) != {"group_by", "where_field", "equals"}
            or not all(isinstance(v, str) for v in spec.values())
        ):
            raise ValueError("Invalid query fields")
        g, p, v = spec["group_by"], spec["where_field"], spec["equals"]
        if g not in SCHEMA or p not in SCHEMA or p == g or v not in SCHEMA[p]:
            raise ValueError("Unsupported query")
        weights = torch.zeros(len(SCHEMA[g]), len(VALUES), dtype=dtype)
        for i, value in enumerate(SCHEMA[g]):
            weights[i, VALUES.index(value)] = 1
            weights[i, VALUES.index(v)] = 1
        self.register_buffer("routing", weights)

    def forward(self, features):
        return F.relu(F.linear(features, self.routing) - 1)


def compile_query(spec, dtype):
    return nn.Sequential(Encoder(dtype), Query(spec, dtype)).eval()
