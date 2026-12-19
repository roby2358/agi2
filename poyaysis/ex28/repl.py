#!/usr/bin/env python3
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from events import read
from experiment_repl import run

if __name__ == "__main__":
    operator = json.loads((HERE / "operator.json").read_text())
    groups = json.loads((HERE.parent / "ex27/groups.json").read_text())

    def show(text):
        triple = read(text, operator, groups)
        return " | ".join(triple) if triple else "No supported reading."

    run(
        __file__,
        "Replay the compiled passive-to-active operator",
        artifacts={"/operator": "operator.json"},
        commands={"/read": ("show the normalized event", show)},
    )
