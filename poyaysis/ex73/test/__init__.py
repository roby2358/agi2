"""Make the sibling ex72 package available to isolated replay workers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
