#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run

if __name__ == "__main__":
    run(
        __file__,
        "Compare open verb prediction with same-story choices",
        artifacts={
            "/open": "results.json",
            "/choices": "choices.json",
        },
    )
