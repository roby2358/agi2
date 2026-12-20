#!/usr/bin/env python3
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    python = HERE.parents[1] / ".venv/bin/python"
    if python.is_file() and python.parent.parent != Path(sys.prefix):
        os.execv(python, [str(python), *sys.argv])
    sys.path.insert(0, str(HERE.parent / "ex62"))
    from play import chat

    chat(HERE)
