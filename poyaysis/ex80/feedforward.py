"""Bring the frozen feed-forward studies into the ex80 workbench."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ex81 import repl as arithmetic
from ex82 import repl as routes
from ex83 import repl as families

REPORTS = {
    "/ff": (arithmetic.run, "/scores"),
    "/routes": (routes.show, "/scores"),
    "/pairs": (routes.show, "/pairs"),
    "/families": (families.show, "/families"),
    "/cues": (families.show, "/cues"),
    "/effects": (families.show, "/scores"),
    "/swap": (families.show, "/swap"),
}
HELP = "/ff  /routes  /pairs  /families  /unit 1 58  /effects  /cues  /swap"


def report(line):
    if line.startswith("/unit "):
        try:
            families.show(line)
        except (ValueError, KeyError):
            print("+ Choose an anchor from /families, for example /unit 1 58")
        return True
    if line not in REPORTS:
        return False
    show, command = REPORTS[line]
    show(command)
    return True
