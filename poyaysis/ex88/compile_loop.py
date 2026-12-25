"""Lower the shipped intertwined program to fixed tensors for loop.py."""

import json
from pathlib import Path
import torch
from loop import Loop
from rank import inputs, tables, SIM, V


def rounded(w):
    scale = w.abs().amax(0) / 15
    return (w / scale.masked_fill(scale == 0, 1)).round() * scale


def grouped(m, group):
    (s, ds), (v, dv) = tables(m, group)
    pairs = torch.zeros(V * V, dtype=torch.bool)
    values = torch.zeros(V, dtype=torch.bool)
    pairs[group["pairs"]] = True
    values[group["characters"]] = True
    return s + ds * pairs.view(V, V), v + dv * values[:, None]


def reduce_head(m, i, lift):
    q, k, v, o = [m.W[f"layers.1.heads.{i}.{name}"].T for name in "qkvo"]
    parts = [
        rounded((lift @ q)[:, sl] @ (lift @ k)[:, sl].T / 128**0.5)
        for sl in (slice(64), slice(64, None))
    ]
    value = rounded(lift @ v @ o @ lift[:-1].T)
    return *parts, value


def compile_program(m, group):
    config = json.loads((SIM / "projection.json").read_text())
    lift = m.embed.new_tensor(config["basis"] + [config["offset"]])
    paths = torch.tensor(json.loads((SIM / "feedforward.json").read_text())["paths"])
    weights = m.W
    scores, values = grouped(m, group)
    heads = [reduce_head(m, i, lift) for i in range(2)]
    output = weights["layers.0.second"].T
    write = sum(rounded(output * (paths == i)[:, None]) for i in range(3))
    return dict(
        embed=m.embed,
        readout=m.unembed.T,
        bias=weights["bias"],
        pointer=torch.stack([weights["pointer." + s].T for s in "qk"]),
        position=torch.stack([weights[f"position.{i}"] for i in range(3)]),
        token_scores=scores,
        token_values=values,
        lift=lift,
        restore=m.embed.new_tensor(config["restore"]),
        state_scores=torch.stack([matrix for head in heads for matrix in head[:2]]),
        state_values=torch.stack([h[2] for h in heads]),
        recognize=torch.cat(
            [rounded(weights[f"layers.{i}.first"].T) for i in range(2)], 1
        ),
        express=torch.cat([write, rounded(weights["layers.1.second"].T)]),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    m, _, group = inputs()
    program = compile_program(m, group)
    compiled = torch.jit.script(
        Loop({k: v.contiguous().clone() for k, v in program.items()})
    )
    compiled.save("build/loop.pt")
    Path("build/vocab.json").write_text(json.dumps(m.vocab, ensure_ascii=False))
    print(sum(v.numel() for v in program.values()), "compiled scalar entries")
