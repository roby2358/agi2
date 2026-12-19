#!/usr/bin/env python3
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run
from spans import chunk

if __name__ == "__main__":
    groups = json.loads(Path(__file__).with_name("groups.json").read_text())
    run(
        __file__,
        "Group words using the induced span bank",
        artifacts={"/groups": "groups.json"},
        commands={
            "/chunk": (
                "show the spans in a sentence",
                lambda text: " | ".join(chunk(text, groups)),
            )
        },
    )
