#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run, use_dependencies


if __name__ == "__main__":
    use_dependencies("numpy")
    from ccg import parse

    def trace(sentence):
        triple, steps = parse(sentence)
        return "\n".join([*steps, " → ".join(triple)])

    run(
        __file__,
        "Replay active CCG reductions with compiled heads",
        commands={
            "/ccg": ("trace the reductions of a sentence", trace),
        },
        artifacts={"/notes": "NOTES.md"},
    )
