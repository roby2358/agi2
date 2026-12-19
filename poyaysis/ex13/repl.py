#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run

if __name__ == "__main__":
    run(
        __file__,
        "Inspect the saved head interventions",
        artifacts={
            "/effects": "results/A0-effects.csv",
            "/widths": "results/A0-widths.csv",
        },
    )
