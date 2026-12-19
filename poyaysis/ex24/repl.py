#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run

if __name__ == "__main__":
    run(
        __file__,
        "Inspect witnesses from the large semantic index",
        artifacts={
            "/summary": "results/summary3000.json",
            "/passages": "results/passages.json",
        },
    )
