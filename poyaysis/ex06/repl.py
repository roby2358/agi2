#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiment_repl import launch

if __name__ == "__main__":
    launch(
        Path(__file__).parent / "chat_parrot.py", dependencies=("torch", "tokenizers")
    )
