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
    pad = bytes([PAD])
    read = bytes([READ])
    data = bytearray().join(line.ljust(WIDTH, pad) + read for line in lines)
    return torch.frombuffer(data, dtype=torch.uint8).view(-1, WIDTH + 1)


def binary(score):
    return F.relu(2 * score - 0.5) - F.relu(2 * score - 1.5)


class Encoder(nn.Module):
    """Rank opening quotes, then read nine following bytes per slot."""

    def __init__(self, dtype):
        super().__init__()
        # The opening quote is guaranteed by the rank heads. Zero means wildcard.
        words = [list((word + '"').encode().ljust(9, b"\0")) for word in WORDS]
        self.register_buffer("words", torch.tensor(words, dtype=dtype))
        self.register_buffer("ranks", torch.arange(1, 16, 2, dtype=dtype))
        self.register_buffer(
            "key_for_value", torch.tensor([[1, 0]] * 2 + [[0, 1]] * 3, dtype=dtype)
        )

    def starts(self, x):
        # Scalar identity embedding. Only byte 34 has positive quote activation.
        d = x[:, :WIDTH] - 34
        quote = F.relu(1 - F.relu(d) - F.relu(-d))
        # All records share one uniform causal attention map. Its first
        # column is the reciprocal prefix length at every position.
        causal = x.new_full((WIDTH, WIDTH), -torch.inf).triu(1).softmax(-1)
        fraction = quote @ causal.T
        delta = fraction[:, None, :] - self.ranks[:, None] * causal[:, 0]
        distance = F.relu(delta) + F.relu(-delta)
        # A missing rank selects the dummy window at logit 32.
        logits = 64 * quote[:, None, :] - 8192 * distance
        return F.pad(logits, (0, 1), value=32).softmax(-1)

    def ordinals(self, ids):
        x = ids.to(self.words.dtype)
        read = self.starts(x)
        # Local softmax heads have fixed relative keys at offsets 1..9.
        # Associate read @ (windows @ local) to mix offsets only eight times.
        windows = F.pad(x[:, 1:], (0, 9)).unfold(1, 9, 1).contiguous()
        local = (32 * torch.eye(9, dtype=x.dtype, device=x.device)).softmax(-1)
        slots = ((read @ windows) @ local).reshape(-1, 4, 2, 9)
        return torch.cat(
            (
                self.match(slots[:, :, 0], self.words[:2]),
                self.match(slots[:, :, 1], self.words[2:]),
            ),
            dim=-1,
        )

    @staticmethod
    def match(values, words):
        delta = values[:, :, None, :] - words
        error = F.relu(delta) + F.relu(-delta)
        required = F.relu(error - 130 * F.relu(1 - words))
        return binary(1 - required.sum(-1))

    def bind(self, slots):
        keys = F.linear(slots[:, :, :2], self.key_for_value)
        return F.relu(keys + slots[:, :, 2:] - 1).sum(1)

    def forward(self, ids):
        return self.bind(self.ordinals(ids))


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
