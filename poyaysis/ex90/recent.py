"""Transfer ex96's window to a phase-blind recurrent block, separately from H."""

import json
from pathlib import Path

import torch
from torch import Tensor
from address import moments, solve
from compiler import fit, original_values
from hard_positions import behavior, paired
from rank import inputs, tables, SIM
from review_sets import reviews
from shared import mix
from structural import Block, Recurrent, augmented


def masks(n: int, recent: bool, x: Tensor):
    index = torch.arange(n, device=x.device)
    width = index[:, None] + 1
    lag = index[:, None] - index
    # Score planes are indexed by the source token, before split-key shifting.
    slots = (2 * width - 1) // 4
    distance = lag if recent else index[None, :]
    current = 2 * distance < slots
    previous = (2 * distance - 1 < slots) if recent else (2 * distance + 1 < slots)
    values = distance < width // 4
    return torch.stack([previous, current, previous, current]), values


class WindowBlock(Block):
    def __init__(self, base, near, far, recent=True):
        super().__init__(far[0], far[1], base.recognize, base.express, base.position)
        self.register_buffer("near_forms", near[0].contiguous().clone())
        self.register_buffer("near_values", near[1].contiguous().clone())
        self.recent = recent

    def forward(self, x: Tensor) -> Tensor:
        keys, values = masks(x.size(1), self.recent, x)
        z = augmented(x).unsqueeze(1)
        parts = torch.where(
            keys,
            z @ self.near_forms @ z.transpose(-1, -2),
            z @ self.forms @ z.transpose(-1, -2),
        )
        weights = mix(parts, self.position)
        local = weights * values
        mid = x + (
            local @ (z @ self.near_values) + (weights - local) @ (z @ self.values)
        ).sum(1)
        return mid + self.activation(mid) @ self.express


def compile_windows(m, group, ids, teacher, base):
    w = teacher.w
    x = w["embed"][ids]
    after = teacher(ids)[1][1]
    eye = torch.eye(128, dtype=x.dtype)
    later = moments(w, after, ids, 1, eye)
    source = torch.cat([augmented(y).flatten(0, 1) for y in (x, after)])
    target = original_values(w, after, ids, 1).transpose(1, 2).reshape(-1, 256)

    def maps(scores, values):
        first = moments({"token_scores": scores}, x, ids, 0, eye)
        local = values[:, ids].permute(1, 2, 0, 3).reshape(-1, 256)
        value = (
            fit(source, torch.cat([local, target])).reshape(129, 2, 128).transpose(0, 1)
        )
        return solve([first, later]), value

    (s, ds), (v, dv) = tables(m, group)
    basis = torch.tensor(
        json.loads((SIM / "value_basis.json").read_text()), dtype=x.dtype
    )
    far = maps(s, v + (dv @ basis.mT) @ basis)
    near = maps(s + ds, v + dv)

    def one(pair):
        return Block(pair[0], pair[1], base.recognize, base.express, base.position)

    blocks = {
        "far": one(far),
        "near": one(near),
        "recent": WindowBlock(base, near, far),
        "oldest": WindowBlock(base, near, far, False),
    }
    return {name: Recurrent(w, block) for name, block in blocks.items()}


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, group = inputs()
    teacher = torch.jit.load("../ex88/build/loop.pt")
    h = torch.jit.load("build/structural.pt")
    models = compile_windows(m, group, train[:192], teacher, h.block)
    for name in ("recent", "near"):
        filename = f"build/{name}.pt"
        torch.jit.script(models[name]).save(filename)
        models[name] = torch.jit.load(filename)
    output = {}
    for name, ids, ref, subsets in reviews(m, train, 90000):
        baseline = h(ids)
        rows = {"H": behavior(baseline, ref, subsets)}
        predictions = {k: net(ids) for k, net in models.items()}
        for key, p in predictions.items():
            rows[key] = behavior(p, ref, subsets)
            rows[key]["vs_H"] = paired(p, baseline, ref, subsets["miss"])
            rows[key]["recent_minus_arm"] = paired(
                predictions["recent"], p, ref, subsets["miss"]
            )
            print(name, key, rows[key]["miss"]["top"], flush=True)
        output[name] = rows
    Path("recent.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
