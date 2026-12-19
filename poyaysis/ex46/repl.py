#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from compose import load, read
from experiment_repl import run


if __name__ == "__main__":
    model = load()
    joins = json.loads(Path(__file__).with_name("joins.json").read_text())

    def show(text):
        return (
            "\n".join(
                "; ".join(" ".join(edge) for edge in chain)
                for chain in sorted(read(model, joins, text))
            )
            or "No grounded reading."
        )

    run(
        __file__,
        "Replay learned clause attachment",
        commands={
            "/read": ("read a clause joined with who or and", show),
        },
    )
