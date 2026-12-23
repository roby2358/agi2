#!/usr/bin/env python3
"""Compare five continuations without seeing their names."""

import json
import os
import random
import sys
from pathlib import Path

if __name__ == "__main__":
    python = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])
from audit import Sources
from generate import CACHE, NAMES, SEEDS, TOK, generate, load


def compare(prompt, seed, mode, models, settings):
    ids = TOK.encode(prompt).ids
    names = NAMES.copy()
    random.shuffle(names)
    results = {}
    for label, name in zip("ABCDE", names):
        if (name, seed) not in models:
            models[name, seed] = load(name, seed)
        t = settings[f"{name}{seed}"]["temperature"]
        r = generate(models[name, seed], [ids], mode, t, seed)[0]
        results[label] = (name, r["ids"])
        print("+", label, TOK.decode(r["ids"]))
    return ids, results


def chat():
    if not (CACHE / "sources.json").exists():
        print("+ Run just cc-prepare first.")
        return
    settings = json.loads((Path(__file__).parent / "settings.json").read_text())
    seed, mode = 710, "greedy"
    models = {}
    results = {}
    index = None
    print("+ Enter a prompt or /help. Greedy, seed 710.")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/reveal":
            for label, (name, _) in results.items():
                print("+", label, name)
        elif line == "/matches":
            if index is None:
                index = Sources(json.loads((CACHE / "sources.json").read_bytes()))
            for label, (_, out) in results.items():
                audit = index.audit(ids, out)
                start, n, row, pos = audit["source"]
                print(
                    "+",
                    label,
                    "longest",
                    n,
                    "tokens at row",
                    row,
                    "offset",
                    pos,
                    repr(TOK.decode(out[start : start + n])),
                )
                for i, j, row, pos in audit["spans"]:
                    print(
                        "+",
                        label,
                        i,
                        j,
                        "row",
                        row,
                        "offset",
                        pos,
                        repr(TOK.decode(out[i:j])),
                    )
        elif line in ("/sample", "/greedy", "/penalty"):
            mode = line[1:]
            print("+", mode)
        elif line in [f"/seed {s}" for s in SEEDS]:
            seed = int(line.split()[1])
            print("+ Seed", seed)
        elif line.startswith("/"):
            print(
                "+ /greedy /penalty (4×) /sample /seed 710|711|712 /matches /reveal /quit"
            )
        else:
            ids, results = compare(line, seed, mode, models, settings)


if __name__ == "__main__":
    chat()
