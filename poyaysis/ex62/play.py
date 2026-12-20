"""Explore frozen readouts and switch between raw and penalized decoding."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex60"))
from block import attention, base, norm

from ex59.decoding import DEFAULT, change, pick


def models(folder):
    if folder.name == "ex62":
        data = json.loads((folder / "results.json").read_text())
        with np.load(folder / "heads.npz") as f:
            for name, row in data["choices"].items():
                yield name, (row["test"], [f["u"][:, row["ids"]]], f[name])
    else:
        for method in ("structural", "incremental", "damped"):
            data = json.loads((folder / (method + ".json")).read_text())
            with np.load(folder / (method + ".npz")) as f:
                for d, row in enumerate(data["depths"]):
                    yield (
                        method + str(d),
                        (row["test"], f["heads"][:d], f["readouts"][d]),
                    )


def generate(tok, x, name, model, prompt, penalty):
    _, layers, w = model
    ids = tok.encode(prompt).ids
    for _ in range(24):
        h = x[ids[-61:]]
        for d, u in enumerate(layers):
            if u.shape[1] == 0:
                h = np.zeros((1, 0))
                break
            a, _, delta = attention(h, u, np.arange(len(h)))
            if w.shape[0] != 65:
                h = a
            else:
                h = norm(h + delta * (0.125 if name.startswith("damped") and d else 1))
        ids.append(pick(np.r_[1, h[-1]] @ w, ids, penalty))
    return tok.decode(ids)


def chat(folder):
    tok, x, *_ = base()
    available = dict(models(folder))
    name = "incremental" if folder.name == "ex62" else "damped4"
    penalty = DEFAULT
    print(f"+ {name} · Enter a prompt or /help.")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if not line:
            continue
        if not sys.stdin.isatty():
            print(">", line)
        cmd, _, arg = line.partition(" ")
        if cmd == "/quit":
            break
        if cmd == "/scores":
            print("+ Model             Loss      Top 1    Top 5")
            for key, (r, _, _) in available.items():
                print(f"+ {key:16} {r['loss']:.6f} {r['top1']:8.3%} {r['top5']:8.3%}")
        elif cmd == "/model" and arg in available:
            name = arg
            print("+", name)
        elif cmd == "/penalty":
            penalty = change(line, penalty)
        elif line.startswith("/"):
            print(
                "+ /scores lists models · /model NAME · /penalty N (default 4, 1 disables) · /quit"
            )
        else:
            print(
                "+",
                generate(tok, x, name, available[name], line, penalty).replace(
                    "\n", "\n+ "
                ),
            )
