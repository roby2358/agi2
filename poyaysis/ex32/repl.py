#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import run

if __name__ == "__main__":
    run(
        __file__,
        "Inspect the shared and independent adapter factors",
        artifacts={
            "/bank": "bank.npz",
            "/control": "control.npz",
            "/exceptions": "exceptions.npz",
        },
    )
