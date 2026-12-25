#!/usr/bin/env python3
"""Run the exported loop with only PyTorch, the program and its vocabulary."""
import json
from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parent
HELP = "/recent  /model H|recent|near  /scores  /balanced  /depth  /probe  /samples  /passes 2  /seed 90  /quit  or enter a poem opening"


def show(dataset):
    print("+ Positions", dataset["counts"])
    print(
        "+ A mechanical, B addressing, C values, D FFN, E BC, F BD, G CD, H fully shared."
    )
    print(
        "+ Miss = last-two table fails. Both = original second attention removal also fails."
    )
    print("+ Model       Daughter     Miss    Both    ex88     TV vs Daughter")
    for name, row in dataset["arms"].items():
        print(
            f"+ {name:11} {row['all']['top']:8.2%} {row['miss']['top']:8.2%} {row['both']['top']:7.2%} {row['sim']['top']:7.2%} {row['all']['tv']:10.4f}"
        )


def depth(data, samples):
    info = json.loads((ROOT / "dynamics.json").read_text())
    if samples:
        print("+ Opening", info["opening"])
        for n, row in info["generation"].items():
            print("+", n, row["sample"].replace("\n", "↵"))
        return
    print("+ Passes  Daughter   Miss     RMS   Nearest retained   Adjacent repeats")
    for n, row in data["poems"]["depth"].items():
        print(
            f"+ {n:6} {row['all']['top']:8.2%} {row['miss']['top']:8.2%} {row['rms']:7.3f} {info['neighbors'][n]['retained']:12.2%} {info['generation'][n]['repeat']:17.2%}"
        )


def recent():
    path = ROOT / "recent.json"
    if not path.exists():
        print("+ Run just cc-recent first.")
        return
    print(
        "+ Near fits individual targets. Far fits group targets. Recent and oldest use both."
    )
    print(
        "+ Corpus    Loop       All    Miss   Both    TV     Miss gain vs H [95%] in points"
    )
    for corpus, rows in json.loads(path.read_text()).items():
        for name, row in rows.items():
            gain, lo, hi = [100 * x for x in row.get("vs_H", [0, 0, 0])]
            print(
                f"+ {corpus:9} {name:7} {row['all']['top']:6.2%} {row['miss']['top']:6.2%} {row['both']['top']:6.2%} {row['all']['tv']:.4f}  {gain:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            )


def poem(text, passes, seed, artifact):
    import torch

    torch.set_num_threads(2)
    net = torch.jit.load(str(artifact))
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
        p = net(torch.tensor([ids]), passes)
        weights = p[0, -1].pow(1 / 0.85)
        weights[1] = 0
        token = int(torch.multinomial(weights, 1, generator=rng))
        if len(ids) == 128:
            ids = ids[-64:]
        ids.append(token)
        text += vocab[token]
    print("+", text.replace("\n", "\n+ "))


def main():
    passes, seed = 2, 90
    models = {"H": "structural", "recent": "recent", "near": "near"}
    artifact = ROOT / "build/structural.pt"
    data = json.loads((ROOT / "results.json").read_text())
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line == "/recent":
            recent()
        elif line.startswith("/model "):
            name = line[7:].strip()
            if name not in models:
                print("+ Use /model H, /model recent or /model near")
                continue
            path = ROOT / "build" / (models[name] + ".pt")
            if not path.exists():
                print("+ Build H with just cc-structural, then run just cc-recent.")
                continue
            artifact = path
            print(
                "+ Generation model",
                name,
                "· /scores and /depth describe the original experiment",
            )
        elif line in ("/scores", "/balanced"):
            show(data["poems" if line == "/scores" else "balanced"])
        elif line == "/probe":
            print("+ Relative errors against ex88 on original inputs except live state")
            print("+ Corpus   Pass  Score-only  Value-only  FFN write  Live state")
            for corpus, rows in json.loads((ROOT / "probe.json").read_text()).items():
                for i, row in enumerate(rows, 1):
                    print(
                        f"+ {corpus:9} {i}",
                        *(
                            f"{row[k]:10.4f}"
                            for k in (
                                "scores_only",
                                "values_only",
                                "ffn_write",
                                "live_state",
                            )
                        ),
                    )
        elif line in ("/depth", "/samples"):
            depth(data, line == "/samples")
        elif line.startswith(("/seed ", "/passes ")):
            try:
                cmd, num = line.split()
                value = int(num)
                if cmd == "/seed" and 0 <= value < 2**63:
                    seed = value
                elif cmd == "/passes" and 1 <= value <= 32:
                    passes = value
                else:
                    raise ValueError
                print("+", passes, "passes, seed", seed)
            except ValueError:
                print("+ Use 1–32 passes and a nonnegative 63-bit seed.")
        elif not line or line.startswith("/"):
            print("+", HELP)
        elif not artifact.exists():
            print("+ Run just cc-structural to generate poems.")
        else:
            poem(line, passes, seed, artifact)


if __name__ == "__main__":
    python = ROOT.parents[1] / ".venv/bin/python"
    if python.exists() and Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), str(Path(__file__).resolve())])
    main()
