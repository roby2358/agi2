#!/usr/bin/env python3
"""Use the frozen model with the portable reference head implementation."""

import os
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

from engine import np, TOK, X, GRAM
from ex67.spans import responses, compile_group
from ex59.decoding import pick, change


def load(name):
    path = (
        HERE / "model.npz"
        if name == "predictive_700"
        else HERE / "cache" / f"{name}.npz"
    )
    return read_model(path)


def read_model(path):
    with np.load(path) as f:
        heads = json.loads(str(f["heads"]))
        return heads, [compile_group([h]) for h in heads], f["w"]


def predict(model, ids):
    _, groups, w = model
    context = np.array(ids[-16:])
    pos = np.arange(len(context))
    a = [responses(context, pos, GRAM, g)[-1, 0] for g in groups]
    return np.r_[1, X[ids[-1]], a] @ w


def chat():
    results = json.loads((HERE / "results.json").read_text())
    session(results, "predictive_700", load, "ex70", {})


def session(results, name, loader, title, commands):
    model = loader(name)
    length = 24
    penalty = 4
    print(f"+ {title} · {name} · Type /help or a prompt.")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not line:
            continue
        if not sys.stdin.isatty():
            print(">", line)
        cmd, _, arg = line.partition(" ")
        if cmd == "/quit":
            return
        if cmd == "/scores":
            print("+ Model                  Loss    Top 1    Top 5")
            for key, r in results.items():
                m = r["all"]
                print(f"+ {key:18} {m['loss']:.6f} {m['top1']:8.3%} {m['top5']:8.3%}")
        elif cmd == "/model":
            if arg in results:
                try:
                    model = loader(arg)
                    name = arg
                except FileNotFoundError:
                    print("+ Rebuild the sweep for alternate models.")
            print("+ Model", name)
        elif cmd == "/heads":
            print("+ Round · width · source passage")
            for h in model[0]:
                print(f"+ {h['born']:5}   {h['n']:5}   {TOK.decode(h['source'])!r}")
        elif cmd == "/length":
            if arg.isdecimal() and len(arg) < 4 and int(arg) > 0:
                length = int(arg)
            print("+ Length", length)
        elif cmd == "/penalty":
            penalty = change(line, penalty)
        elif cmd == "/next" and arg.strip():
            out = predict(model, TOK.encode(arg).ids)
            print(
                "+ Top five by raw score",
                ", ".join(repr(TOK.decode([int(i)])) for i in np.argsort(-out)[:5]),
            )
        elif cmd in commands:
            commands[cmd](name)
        elif cmd.startswith("/"):
            if commands:
                print("+", " · ".join(commands))
            print(
                "+ /scores · /model NAME · /heads · /next PROMPT · /length N · /penalty N · /quit"
            )
        else:
            ids = TOK.encode(line).ids
            for _ in range(length):
                ids.append(pick(predict(model, ids), ids, penalty))
            print("+", TOK.decode(ids).replace("\n", "\n+ "))


if __name__ == "__main__":
    chat()
