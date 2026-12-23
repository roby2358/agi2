"""Add a second query to the ex72 state dictionary without modifying its tensors."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ex72.model import Q1, SCHEMA, Query, binary, compile_query

SOURCE = HERE.parent / "ex72"
REFERENCE = json.loads((SOURCE / "results.json").read_text())
Q2 = {"group_by": "shape", "where_field": "color", "equals": "red"}
PRECISIONS = {"float64": torch.float64, "float32": torch.float32}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def hashes(module):
    return {
        key: sha(value.contiguous().numpy().tobytes())
        for key, value in module.state_dict().items()
    }


def verify_original(name, model):
    archive = SOURCE / "cache" / f"{name}.pt"
    reference = REFERENCE[name]["artifact"]
    if (
        sha(archive.read_bytes()) != reference["sha256"]
        or hashes(model) != reference["buffers"]
    ):
        raise RuntimeError("Ex72 artifact or tensors differ from the reference")
    return archive


def original(name):
    model = compile_query(Q1, PRECISIONS[name])
    archive = SOURCE / "cache" / f"{name}.pt"
    model.load_state_dict(torch.load(archive, weights_only=True), strict=True)
    verify_original(name, model)
    return model


class Parallel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.q2 = Query(Q2, base[1].routing.dtype)

    def forward(self, ids):
        features = self.base[0](ids)
        return self.base[1](features), self.q2(features)


class SlotHeads(nn.Module):
    """Each fixed query attends to the slot with the matching key bit."""

    def __init__(self, spec, dtype):
        super().__init__()
        self.readout = Query(spec, dtype)
        fields = [spec["group_by"], spec["where_field"]]
        self.register_buffer(
            "queries",
            torch.tensor(
                [[32 * int(k == field) for k in SCHEMA] for field in fields],
                dtype=dtype,
            ),
        )
        routing = torch.tensor(
            [
                [int(k == field) for k, values in SCHEMA.items() for _ in values]
                for field in fields
            ],
            dtype=dtype,
        )
        self.register_buffer(
            "projection", torch.cat([torch.diag(row) for row in routing], dim=1)
        )

    def forward(self, slots):
        scores = self.queries @ slots[:, :, :2].transpose(1, 2) / (2**0.5)
        retrieved = binary(scores.softmax(-1) @ slots[:, :, 2:])
        # Fixed projections select group and predicate coordinates from their own heads.
        features = F.linear(retrieved.flatten(1), self.projection)
        return self.readout(features)


class Exposed(nn.Module):
    """Fan out ex72's ordinal tensor. Keep its exact binding operations for Q1."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, ids):
        e = self.encoder
        slots = e.ordinals(ids)
        keys = F.linear(slots[:, :, :2], e.key_for_value)
        bound = F.relu(keys + slots[:, :, 2:] - 1)
        return (e.ones[:1] @ e.ones[:4].T @ bound).squeeze(1), slots


class Attention(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.exposed = Exposed(base[0])
        self.q1 = base[1]
        self.q2 = SlotHeads(Q2, self.q1.routing.dtype)

    def forward(self, ids):
        features, slots = self.exposed(ids)
        return self.q1(features), self.q2(slots)


BUILD = {"parallel": Parallel, "attention": Attention}
