"""Deployable tied addressing. The scorer can read only the live state."""

import torch
from torch import Tensor
from loop import Loop, causal, rms


def mix(parts: Tensor, position: Tensor) -> Tensor:
    n = parts.size(-1)
    scores = parts[:, 1::2] + position[:2, :n, :n]
    scores[:, :, :, 1:] += parts[:, ::2, :, :-1]
    return causal(scores).softmax(-1)


def features(x: Tensor, basis: Tensor) -> Tensor:
    return torch.cat([rms(x) @ basis, torch.ones_like(x[:, :, :1])], 2)


def attention(x: Tensor, basis: Tensor, forms: Tensor, position: Tensor) -> Tensor:
    z = features(x, basis).unsqueeze(1)
    return mix(z @ forms @ z.transpose(-1, -2), position)


class Shared(Loop):
    def __init__(self, w, basis, forms):
        super().__init__(
            {k: v for k, v in w.items() if k not in ("state_scores", "token_scores")}
        )
        self.register_buffer("basis", basis)
        self.register_buffer("forms", forms)

    def step(self, ids: Tensor, x: Tensor, phase: int) -> tuple[Tensor, Tensor]:
        a = attention(x, self.basis, self.forms, self.w["position"])
        return advance(self.w, ids, x, a, phase)


def compact(x: Tensor, lift: Tensor) -> Tensor:
    y = x @ lift[:-1].T
    z = torch.cat([y, torch.ones_like(y[:, :, :1])], 2)
    return z / ((z @ lift).square().mean(2, keepdim=True) + 1e-6).sqrt()


def advance(
    w: dict[str, Tensor], ids: Tensor, x: Tensor, a: Tensor, phase: int
) -> tuple[Tensor, Tensor]:
    if phase == 0:
        v = w["token_values"][:, ids].transpose(0, 1)
        update = (a @ v).sum(1)
    else:
        h = compact(x, w["lift"])
        v = h.unsqueeze(1) @ w["state_values"]
        update = (a @ v).sum(1) @ w["lift"][:-1] + w["restore"]
    mid = x + update
    units = (rms(mid) @ w["recognize"]).relu()
    active = torch.cat([(1 - phase) * units[:, :, :128], phase * units[:, :, 128:]], 2)
    return mid, mid + active @ w["express"]
