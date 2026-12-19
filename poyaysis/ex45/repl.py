#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from experiment_repl import run
from opaque import decode


if __name__ == "__main__":
    model = json.loads(Path(__file__).with_name("model.json").read_text())

    def read(text):
        options = sorted(decode(model, text))
        return (
            "\n".join(
                f"{a} | {v} | {b} -> IDs {model['entities'][a]}, {model['verbs'][v]}, {model['entities'][b]}"
                for a, v, b in options
            )
            or "No grounded reading."
        )

    run(
        __file__,
        "Read sentences using induced label bindings",
        commands={
            "/read": ("show the grounded triple and its graph IDs", read),
        },
    )
