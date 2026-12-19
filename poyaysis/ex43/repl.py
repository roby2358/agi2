#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from experiment_repl import run
from grammar import readings, render


if __name__ == "__main__":
    forms = json.loads(Path(__file__).with_name("forms.json").read_text())

    def say(text):
        edge = tuple(x.strip() for x in text.split("|"))
        if len(edge) != 3 or not all(edge):
            raise ValueError("Use /say subject | verb stem | object.")
        return "\n".join(render(form, edge) for form in forms)

    def read(text):
        options = sorted({edge for form in forms for edge in readings(form, text)})
        return "\n".join(" | ".join(edge) for edge in options) or "No reading."

    run(
        __file__,
        "Replay the learned surface templates",
        commands={
            "/say": ("render one edge with each template", say),
            "/read": ("show possible triples", read),
        },
    )
