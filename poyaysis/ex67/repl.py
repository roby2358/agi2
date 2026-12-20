#!/usr/bin/env python3
"""Try the mixed span model and inspect the head allocation."""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

from spans import compile_group, responses, np
from ex60.block import base, attention
from ex59.decoding import change, pick


def load(name):
    tok, x, *_ = base()
    choices = json.loads((HERE / "choices.json").read_text())
    pool = json.loads((HERE / "pool.json").read_text())
    method, width = name.split("_")
    ids = np.array(choices[method]["order"][: int(width)])
    first = choices["unigrams"]
    uni = np.flatnonzero(ids < first)
    if name == f"mixed_{choices['chosen']}":
        with np.load(HERE / "model.npz") as f:
            u, w = f["u"], f["w"]
    else:
        u = np.load(HERE / "cache/u.npy")[:, ids[uni]]
        with np.load(HERE / "cache/readouts.npz") as f:
            w = f[name]
    groups = []
    for n in range(2, 6):
        slots = [
            i for i, k in enumerate(ids) if k >= first and pool[k - first]["n"] == n
        ]
        if slots:
            groups.append((slots, compile_group([pool[ids[i] - first] for i in slots])))
    return tok, x, x @ x.T, u, uni, groups, w


def predict(model, ids):
    _, x, gram, u, uni, groups, w = model
    ids = np.array(ids[-16:])
    a = np.zeros(len(w) - 65, dtype="f")
    if len(uni):
        a[uni] = attention(x, u, ids)[0][-1]
    for slots, compiled in groups:
        if len(ids) >= compiled[0]:
            a[slots] = responses(ids, np.arange(len(ids)), gram, compiled)[-1]
    return np.r_[1, x[ids[-1]], a] @ w


def generate(model, prompt, length, penalty):
    tok = model[0]
    ids = tok.encode(prompt).ids
    for _ in range(length):
        ids.append(pick(predict(model, ids), ids, penalty))
    return tok.decode(ids)


def chat():
    choices = json.loads((HERE / "choices.json").read_text())
    results = json.loads((HERE / "results.json").read_text())["metrics"]
    name = f"mixed_{choices['chosen']}"
    model = load(name)
    penalty = 4
    length = 24
    print(f"+ {name} · Enter a prompt or /help.")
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
            print("+ Model            Loss    Top 1    Top 5")
            for k, v in results.items():
                print(f"+ {k:13} {v['loss']:.6f} {v['top1']:8.3%} {v['top5']:8.3%}")
        elif cmd == "/heads":
            print("+ Budget   1   2   3   4   5  (BPE tokens per span)")
            for k, v in choices["mixed"]["validation"].items():
                print(f"+ {k:>6}  " + " ".join(f"{n:3}" for n in v["counts"]))
        elif cmd == "/penalty":
            penalty = change(line, penalty)
        elif cmd == "/length":
            if arg.isdecimal() and 0 < len(arg) < 7 and int(arg) > 0:
                length = int(arg)
            print("+ Length", length)
        elif cmd == "/model":
            if arg in results:
                try:
                    model = load(arg)
                    name = arg
                except FileNotFoundError:
                    print(
                        "+ Alternate models need the local sweep cache. See NOTES.md."
                    )
            elif arg:
                print("+ Choose a model listed by /scores.")
            print("+ Model", name)
        elif line.startswith("/"):
            print("+ /scores · /heads · /model NAME · /penalty N · /length N · /quit")
        else:
            print("+", generate(model, line, length, penalty).replace("\n", "\n+ "))


if __name__ == "__main__":
    chat()
