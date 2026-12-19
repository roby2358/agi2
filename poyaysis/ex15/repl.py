#!/usr/bin/env python3
import os
from pathlib import Path

if __name__ == "__main__":
    script = Path(__file__).with_name("run.sh")
    os.execvp("sh", ["sh", str(script), "--chat"])
