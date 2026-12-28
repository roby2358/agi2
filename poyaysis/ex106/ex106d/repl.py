#!/usr/bin/env -S uv run --locked python
"""Use the same sampler and controls as ex106b with local Melville weights."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent / "ex106b")]
from ex106b.repl import chat

if __name__ == "__main__":
    chat(ROOT)
