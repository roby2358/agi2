#!/usr/bin/env python3
"""Play with the recurring model and inspect the phrases it selected."""

import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])

sys.path.insert(0, str(HERE.parent / "ex70"))
sys.path.insert(0, str(HERE.parent))
from ex70.repl import read_model, session

DEMO = "recurring_710"


def load(name):
    return read_model(
        HERE / "model.npz" if name == DEMO else HERE / "cache" / f"{name}.npz"
    )


def chat():
    results = json.loads((HERE / "results.json").read_text())

    def errors(name):
        seed = name.rsplit("_", 1)[1]
        print(f"+ Recurring search, order {seed} · selections out of 96")
        for phrase, count in results[f"recurring_{seed}"]["audit"]["sequences"][:10]:
            print(f"+ {count:2}  {phrase!r}")

    session(results, DEMO, load, "ex71", {"/errors": errors})


if __name__ == "__main__":
    chat()
