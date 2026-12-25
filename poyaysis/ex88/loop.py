"""A fixed two-head block with phase-gated inputs and a 256-unit ReLU bank."""

from typing import Dict, List, Tuple
import torch
from torch import Tensor


def rms(x: Tensor) -> Tensor:
    return x / (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def causal(scores: Tensor) -> Tensor:
    n = scores.size(-1)
    mask = torch.ones(n, n, dtype=torch.bool, device=scores.device).triu(1)
    return scores.masked_fill(mask, -torch.inf)


class Loop(torch.nn.Module):
    w: Dict[str, Tensor]

    def __init__(self, program):
        super().__init__()
        self.w = program

    def step(self, ids: Tensor, x: Tensor, phase: int) -> Tuple[Tensor, Tensor]:
        w = self.w
        n = ids.size(1)
        u = w["lift"][:-1]
        y = x @ u.T
        z = torch.cat([y, torch.ones_like(y[:, :, :1])], 2)
        h = z / ((z @ w["lift"]).square().mean(2, keepdim=True) + 1e-6).sqrt()
        query = ids.unsqueeze(2)
        key = ids.unsqueeze(1)
        update = phase * w["restore"].expand_as(x)
        for i in range(2):
            # Split-key compatibility is the sum of two gated feature spaces.
            scores = w["position"][i, :n, :n].expand(ids.size(0), n, n).clone()
            for half in range(2):
                j = 2 * i + half
                token = w["token_scores"][j][query, key]
                state = h @ w["state_scores"][j] @ h.transpose(1, 2)
                component = (1 - phase) * token + phase * state
                if half == 0:
                    scores[:, :, 1:] += component[:, :, :-1]
                else:
                    scores += component
            a = causal(scores).softmax(-1)
            local = w["token_values"][i][ids]
            projected = h @ w["state_values"][i]
            update = update + (1 - phase) * (a @ local) + phase * ((a @ projected) @ u)
        mid = x + update
        units = (rms(mid) @ w["recognize"]).relu()
        active = torch.cat(
            [(1 - phase) * units[:, :, :128], phase * units[:, :, 128:]], 2
        )
        return mid, mid + active @ w["express"]

    def decode(self, ids: Tensor, x: Tensor) -> Tensor:
        w = self.w
        n = ids.size(1)
        h = rms(x)
        q = h @ w["pointer"][0]
        k = h @ w["pointer"][1]
        prev = torch.cat([torch.zeros_like(k[:, :1, :64]), k[:, :-1, :64]], 1)
        keys = torch.cat([prev, k[:, :, 64:]], 2)
        scores = q @ keys.transpose(1, 2) / (128.0**0.5) + w["position"][2, :n, :n]
        logits = h @ w["readout"] + w["bias"][:n]
        both = torch.cat([logits, causal(scores)], 2).softmax(-1)
        return both[:, :, :384].scatter_add(
            2, ids.unsqueeze(1).expand(-1, n, -1), both[:, :, 384:]
        )

    def forward(
        self, ids: Tensor, passes: int = 2, start: int = 0, toggle: bool = True
    ) -> Tuple[Tensor, List[Tensor]]:
        if (
            passes < 1
            or (start != 0 and start != 1)
            or ids.size(1) > 128
            or ids.size(1) < 1
        ):
            raise ValueError("Use positive passes, phase 0 or 1 and 1 to 128 tokens")
        x = self.w["embed"][ids]
        trace = torch.jit.annotate(List[Tensor], [])
        phase = start
        for _ in range(passes):
            mid, x = self.step(ids, x, phase)
            trace.append(mid)
            trace.append(x)
            if toggle:
                phase = 1 - phase
        return self.decode(ids, x), trace
