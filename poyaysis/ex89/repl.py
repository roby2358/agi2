#!/usr/bin/env python3
"""Compare compiled shared addressing and ex88 on saved or live inputs."""
import json
from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parent
HELP = "/scores  /balanced  /attention  /compare 今夜的月  /quit"


def report(dataset, local=False):
    print("+", dataset["count"], "positions,", dataset["miss"], "last-two table misses")
    if local:
        print(
            "+ Attention TV on the same input for each head, smaller is closer to ex88."
        )
        print("+ Rule            Pass 0 H0    H1    Pass 1 H0    H1")
    else:
        print("+ Rule           vs ex88   vs Daughter   Miss  TV vs Daughter")
    for name, row in dataset["scores"].items():
        if local:
            if "local" in row:
                print(
                    f"+ {name:14}",
                    *(f"{v:8.4f}" for phase in row["local"] for v in phase["tv"]),
                )
        else:
            sim = row["sim"]["all"]["top"] if name != "ex88" else 1
            print(
                f"+ {name:14} {sim:8.2%} {row['all']['top']:11.2%} {row['miss']['top']:8.2%} {row['all']['tv']:9.4f}"
            )


def compare(text):
    import torch

    torch.set_num_threads(2)
    folder = ROOT.parent / "ex88/build"
    vocab = json.loads((folder / "vocab.json").read_text())
    if not text.startswith("~"):
        text = "~" + text
    if len(text) > 128:
        print("+ Use up to 128 characters including ~")
        return
    codes = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([[codes.get(c, 1) for c in text]])
    for name, path in [
        ("ex88", folder / "loop.pt"),
        ("shared", ROOT / "build/shared.pt"),
    ]:
        p = torch.jit.load(str(path))(ids)[0][0, -1]
        print("+", name, *(f"{vocab[i]!r} {p[i]:.2%}" for i in p.topk(5).indices))


def main():
    results = json.loads((ROOT / "results.json").read_text())
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line in ("/scores", "/balanced", "/attention"):
            report(
                results["balanced" if line == "/balanced" else "poems"],
                line == "/attention",
            )
        elif line.startswith("/compare "):
            try:
                compare(line[9:])
            except (FileNotFoundError, ValueError) as e:
                print("+ Run just cc-address to build both models.", e)
        else:
            print("+", HELP)


if __name__ == "__main__":
    python = ROOT.parents[1] / ".venv/bin/python"
    if python.exists() and Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), str(Path(__file__).resolve())])
    main()
