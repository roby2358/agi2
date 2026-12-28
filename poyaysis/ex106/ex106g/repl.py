#!/usr/bin/env -S uv run --locked python
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from head_trials import chat

if __name__ == "__main__":
    chat(ROOT.name)
