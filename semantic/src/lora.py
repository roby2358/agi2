"""Additive low-rank adapters for AGI2 attention and feed-forward projections."""

import torch
from torch import nn


class Adapter(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.base = base.requires_grad_(False)
        self.a = nn.Linear(base.in_features, rank, bias=False).to(base.weight)
        self.b = nn.Linear(rank, base.out_features, bias=False).to(base.weight)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.b(self.a(x))


def attach(model, rank=4, alpha=8):
    model.requires_grad_(False)
    for layer in list(model.modules()):
        for name, child in list(layer.named_children()):
            if isinstance(child, nn.Linear) and name in {
                "w_q",
                "w_k",
                "w_v",
                "w_o",
                "fc1",
                "fc2",
            }:
                setattr(layer, name, Adapter(child, rank, alpha))
    return model


@torch.no_grad()
def merge(model):
    for layer in list(model.modules()):
        for name, child in list(layer.named_children()):
            if isinstance(child, Adapter):
                child.base.weight.add_(
                    child.b.weight @ child.a.weight, alpha=child.scale
                )
                setattr(layer, name, child.base)
    return model
