"""Check what the recurrent block preserves, without relying on the output pointer."""

import json
from pathlib import Path
import numpy as np
import torch
from address import raw
from shared import mix
from compiler import original_values
from hard_positions import balanced


def relative(x, y):
    return float((x - y).norm() / y.norm())


def review(model, old, ids):
    _, t = old(ids)
    block = model.block
    rows = []
    initial = old.w["embed"][ids]
    current = initial
    for i, x in enumerate((initial, t[1])):
        mid, out = t[2 * i : 2 * i + 2]
        a = mix(raw(old.w, x, ids, i), old.w["position"])
        v = original_values(old.w, x, ids, i)
        b = block.address(x)
        y = block(x)
        current = block(current)
        rows.append(
            dict(
                source_tv=float((a - b).abs().sum(-1).mean() / 2),
                attention_write=relative((b @ block.value(x)).sum(1), mid - x),
                values_only=relative((a @ block.value(x)).sum(1), mid - x),
                scores_only=relative((b @ v).sum(1), mid - x),
                ffn_write=relative(block.activation(mid) @ block.express, out - mid),
                local_change=relative(y - x, out - x),
                local_state=relative(y, out),
                live_state=relative(current, out),
            )
        )
    return rows


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    old = torch.jit.load("../ex88/build/loop.pt")
    model = torch.jit.load("build/structural.pt")
    results = {
        "poems": review(model, old, torch.tensor(np.load("build/floor90000.npy"))),
        "balanced": review(model, old, balanced(90002, 48)),
    }
    Path("probe.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
