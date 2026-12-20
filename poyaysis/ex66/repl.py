#!/usr/bin/env python3
"""Explore the width sweep and generate from the validation-selected model."""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])
sys.path.insert(0, str(HERE.parent))
import numpy as np

from ex59.decoding import change, pick
from ex60.block import attention, base, norm


def load(name):
    tok, x, *_ = base()
    if name == json.loads((HERE / "results.json").read_text())["chosen"]:
        with np.load(HERE / "model.npz") as f:
            return tok, x, f["u"], f["w"]
    with np.load(HERE / "cache/decoders.npz") as f:
        w = f[name]
    if name in ("norm", "raw"):
        return tok, x, None, w
    method, _, n = name.split("_")
    orders = json.loads((HERE / "choices.json").read_text())
    with np.load(HERE / "cache/stats.npz") as f:
        u = f["u"][:, orders[method][: int(n)]]
    return tok, x, u, w


def predict(x, u, w, name, ids):
    h = x[ids[-1]]
    if name == "norm":
        h = norm(h)
    if u is not None:
        a = attention(x, u, ids[-16:])[0][-1].astype("f").astype(float)
        h = np.r_[h, a] if "_cat_" in name else norm(h + a @ u.T / u.shape[1])
    return np.r_[1, h] @ w


def generate(model, name, prompt, length, penalty):
    tok, x, u, w = model
    ids = tok.encode(prompt).ids
    for _ in range(length):
        ids.append(pick(predict(x, u, w, name, ids), ids, penalty))
    return tok.decode(ids)


def chat():
    results = json.loads((HERE / "results.json").read_text())
    name = results["chosen"]
    model = load(name)
    penalty = 4
    length = 24
    print(f"+ {name} · Enter text or /help.")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if not sys.stdin.isatty():
            print(">", line)
        cmd, _, arg = line.partition(" ")
        if cmd == "/quit":
            break
        if cmd == "/scores":
            print("+ Model                      Loss    Top 1   Top 5   Effective rank")
            for key, r in results["metrics"].items():
                print(
                    f"+ {key:24} {r['loss']:.6f} {r['top1']:7.3%} {r['top5']:7.3%} {r['rank']:8.1f}"
                )
        elif cmd == "/penalty":
            penalty = change(line, penalty)
        elif cmd == "/length":
            try:
                n = int(arg)
                if n < 1:
                    raise ValueError
                length = n
            except ValueError:
                pass
            print("+ Length", length)
        elif cmd == "/model":
            if arg in results["metrics"]:
                try:
                    model = load(arg)
                    name = arg
                except FileNotFoundError:
                    print("+ Rebuild the sweep for alternate decoders. See NOTES.md.")
            elif arg:
                print("+ Choose a name from /scores.")
            print("+ Model", name)
        elif line.startswith("/"):
            print("+ /scores · /model NAME · /penalty N · /length N · /quit")
            print("+ cat keeps head responses separate. avg averages their updates.")
        else:
            print(
                "+", generate(model, name, line, length, penalty).replace("\n", "\n+ ")
            )


if __name__ == "__main__":
    chat()
