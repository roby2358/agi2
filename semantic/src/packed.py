"""Portable weight-only int4 linear layer. Dequantization is floating point."""
import torch
from torch import nn
from torch.nn import functional as F


class PackedLinear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        w = layer.weight.detach().cpu().float()
        self.width = w.shape[1]
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7
        codes = ((w / scale).round().clamp(-7, 7) + 8).byte()
        codes = F.pad(codes, (0, self.width % 2))
        self.register_buffer("codes", codes[:, ::2] | (codes[:, 1::2] << 4))
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().clone())

    def forward(self, x):
        cells = torch.stack((self.codes & 15, self.codes >> 4), dim=-1).flatten(1)
        w = (cells[:, :self.width].float() - 8) * self.scale
        return F.linear(x, w, self.bias)
