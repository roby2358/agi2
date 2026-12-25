"""One recurrent block. The embedding and pointer live outside it."""

import torch
from torch import Tensor
from loop import Loop, rms
from shared import mix


def augmented(x: Tensor) -> Tensor:
    return torch.cat([rms(x), torch.ones_like(x[:, :, :1])], 2)


class Block(torch.nn.Module):
    def __init__(self, forms, values, recognize, express, position):
        super().__init__()
        for name, t in zip(
            ("forms", "values", "recognize", "express", "position"),
            (forms, values, recognize, express, position),
        ):
            self.register_buffer(name, t.contiguous().clone())

    def address(self, x: Tensor) -> Tensor:
        z = augmented(x).unsqueeze(1)
        return mix(z @ self.forms @ z.transpose(-1, -2), self.position)

    def value(self, x: Tensor) -> Tensor:
        return augmented(x).unsqueeze(1) @ self.values

    def activation(self, mid: Tensor) -> Tensor:
        return (rms(mid) @ self.recognize).relu()

    def forward(self, x: Tensor) -> Tensor:
        mid = x + (self.address(x) @ self.value(x)).sum(1)
        return mid + self.activation(mid) @ self.express


class Recurrent(Loop):
    def __init__(self, w, block):
        super().__init__(
            {key: w[key] for key in ("embed", "readout", "bias", "pointer", "position")}
        )
        self.block = block

    def forward(self, ids: Tensor, passes: int = 2) -> Tensor:
        if passes < 1 or ids.size(1) < 1 or ids.size(1) > 128:
            raise ValueError("Expected positive passes and 1 to 128 tokens")
        x = self.w["embed"][ids]
        for _ in range(passes):
            x = self.block(x)
        return self.decode(ids, x)
