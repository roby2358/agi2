"""Quantize only transformer block linear projections, preserving float residuals."""

from copy import deepcopy
import torch
from torch import nn
from torch.ao import quantization as q


def prepare(model, backend="x86"):
    if backend not in torch.backends.quantized.supported_engines:
        raise ValueError("Unsupported quantization backend")
    copy = deepcopy(model).cpu().train()
    copy.clear_mask_cache()
    for block in copy.transformer_blocks:
        for module in list(block.modules()):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Linear):
                    pair = nn.Sequential(q.QuantStub(), child, q.DeQuantStub())
                    pair.qconfig = q.get_default_qat_qconfig(backend)
                    setattr(module, name, pair)
    q.prepare_qat(copy, inplace=True)
    return copy


def convert(model):
    """Convert a calibrated training copy for CPU inference."""
    return q.convert(deepcopy(model).cpu().eval(), inplace=True)
