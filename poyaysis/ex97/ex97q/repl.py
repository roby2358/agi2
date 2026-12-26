#!/usr/bin/env -S uv run --locked python
"""Sample compiled models without loading or rebuilding the slot tables."""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ex97g"))
import json
import numpy as np
from ordered import BUILD, codec, sample, content

HELP = "/near WORD, /mode A|B1|C1|B|C|D, /seed N, /scores, a prompt or /quit"


def near(m, word):
    i = codec.ids[word]
    x = m["embed"][:, 80:104].astype(float)
    x /= np.maximum(1e-10, np.linalg.norm(x, axis=1, keepdims=True))
    if not x[i].any():
        return "no descriptor"
    ranked = np.argsort(-(x @ x[i]), kind="stable")
    return " ".join(
        [
            codec.labels[k]
            for k in ranked
            if k != i and content[k] and codec.labels[k].isalpha()
        ][:6]
    )


def main():
    report = json.loads((ROOT / "results.json").read_text())
    arms = report["prediction"]["order"]
    if not all((BUILD / f"{k}.npz").exists() for k in arms):
        sys.exit("Run just cc-run in ex97q first.")
    models = {}
    for k in arms:
        with np.load(BUILD / f"{k}.npz") as data:
            models[k] = dict(data)
    name, seed = "A", 972100
    print("+", HELP)
    while True:
        try:
            s = input("> ").strip()
        except EOFError:
            break
        cmd, _, arg = s.partition(" ")
        if cmd == "/quit":
            break
        if cmd == "/scores":
            print("+ mode    margin  fresh bits")
            for k, b in zip(arms, report["prediction"]["fresh"]["bits"]):
                print(f"+ {k:4} {report['roles'][k]['margin']:9.4f} {b:9.4f}")
        elif cmd == "/near":
            if arg not in codec.ids:
                print("+ Unknown token")
                continue
            for k, m in models.items():
                print("+", k, near(m, arg))
        elif cmd == "/mode" and arg in arms:
            name = arg
            print("+", name)
        elif cmd == "/seed" and arg.isdecimal():
            seed = int(arg)
            print("+", seed)
        elif s and not cmd.startswith("/"):
            try:
                print(sample(models[name], s, seed))
            except ValueError:
                print("+ Try lower-case words in the D vocabulary.")
        else:
            print("+", HELP)


if __name__ == "__main__":
    main()
