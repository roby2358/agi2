#!/usr/bin/env python3
"""Run the exported loop with only PyTorch, the program and its vocabulary."""
import json
from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parent
HELP = (
    "/scores  /balanced  /errors  /passes 2  /seed 88  /quit  or enter a poem opening"
)


def show(dataset):
    print("+ Positions", dataset["counts"])
    print("+ Phase order  Simulator   Daughter   Miss    Both    TV vs Daughter    RMS")
    for name, row in dataset["runs"].items():
        print(
            f"+ {name:12} {row['vs_sim']['top']:9.2%} {row['all']['top']:9.2%} {row['miss']['top']:7.2%} {row['both']['top']:7.2%} {row['all']['tv']:14.5f} {row['state_rms']:9.4f}"
        )


def poem(text, passes, seed):
    import torch

    torch.set_num_threads(2)
    net = torch.jit.load(str(ROOT / "build/loop.pt"))
    vocab = json.loads((ROOT / "build/vocab.json").read_text())
    codes = {c: i for i, c in enumerate(vocab)}
    if not text.startswith("~"):
        text = "~" + text
    ids = []
    for c in text:
        if len(ids) == 128:
            ids = ids[-64:]
        ids.append(codes.get(c, 1))
    rng = torch.Generator().manual_seed(seed)
    for _ in range(64):
        p, _ = net(torch.tensor([ids]), passes)
        weights = p[0, -1].pow(1 / 0.85)
        weights[1] = 0
        token = int(torch.multinomial(weights, 1, generator=rng))
        if len(ids) == 128:
            ids = ids[-64:]
        ids.append(token)
        text += vocab[token]
    print("+", text.replace("\n", "\n+ "))


def main():
    passes, seed = 2, 88
    data = json.loads((ROOT / "results.json").read_text())
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line in ("/scores", "/balanced"):
            show(data["poems" if line == "/scores" else "balanced"])
        elif line == "/errors":
            for key in ("poems", "balanced"):
                print("+", key, data[key]["errors"])
        elif line.startswith(("/seed ", "/passes ")):
            try:
                cmd, num = line.split()
                value = int(num)
                if cmd == "/seed" and 0 <= value < 2**63:
                    seed = value
                elif cmd == "/passes" and 1 <= value <= 8:
                    passes = value
                else:
                    raise ValueError
                print("+", passes, "passes, seed", seed)
            except ValueError:
                print("+ Use 1–8 passes and a nonnegative 63-bit seed.")
        elif not line or line.startswith("/"):
            print("+", HELP)
        elif not (ROOT / "build/loop.pt").exists():
            print("+ Run just cc-compile to generate poems.")
        else:
            poem(line, passes, seed)


if __name__ == "__main__":
    python = ROOT.parents[1] / ".venv/bin/python"
    if python.exists() and Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), str(Path(__file__).resolve())])
    main()
