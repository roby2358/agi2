"""Bring the frozen feed-forward studies into the ex80 workbench."""

import sys
import json
import subprocess
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ex81 import repl as arithmetic
from ex82 import repl as routes
from ex83 import repl as families
from ex85 import repl as composition


def common(command):
    composition.show(command, ROOT / "ex80/common.json")


def boundaries(command):
    corpus = "balanced" if command.endswith(" balanced") else "poems"
    data = json.loads((ROOT / "ex80/boundaries.json").read_text())[corpus]
    print("+", corpus, data["counts"], "· + restores one original component")
    if command.startswith("/restore"):
        print(
            "+ Model                     All    Miss    Both   Miss gain [95% interval] in points"
        )
    else:
        print("+ Table misses · relative residual errors and projected write metrics")
        print(
            "+ Model                  attention0    ffn0 attention1    ffn1  NRMSE  Skill Capture"
        )
    for name, row in data["scores"].items():
        m = row["miss"]
        if "delta" not in m:
            continue
        if command.startswith("/restore"):
            gain, lo, hi = m["delta"]
            print(
                f"+ {name:24} {row['all']['top']:7.2%} {m['top']:7.2%} {row['both']['top']:7.2%} {100*gain:+6.2f} [{100*lo:+6.2f}, {100*hi:+6.2f}]"
            )
        else:
            values = [
                *m["boundaries"].values(),
                *(m["local"][k] for k in ("nrmse", "skill", "capture")),
            ]
            print(f"+ {name:24}", *(f"{v:7.4f}" for v in values))


REPORTS = {
    **{
        cmd: (boundaries, cmd)
        for cmd in (
            "/restore",
            "/boundaries",
            "/restore balanced",
            "/boundaries balanced",
        )
    },
    "/intertwiner": (
        lambda cmd: composition.show(cmd, ROOT / "ex80/boundaries.json"),
        "/poems",
    ),
    "/common": (common, "/poems"),
    "/balanced": (common, "/balanced"),
    "/compose": (composition.show, "/poems"),
    "/gains": (composition.show, "/gains"),
    "/ff": (arithmetic.run, "/scores"),
    "/routes": (routes.show, "/scores"),
    "/pairs": (routes.show, "/pairs"),
    "/families": (families.show, "/families"),
    "/cues": (families.show, "/cues"),
    "/effects": (families.show, "/scores"),
    "/swap": (families.show, "/swap"),
}
HELP = "/boundaries  /restore [balanced]  /trace PROMPT  /intertwiner  /common  /balanced  /compose  /gains  /ff  /routes  /pairs  /families  /unit 1 58  /effects  /cues  /swap"


def report(line):
    if line.startswith("/trace "):
        if not (ROOT / "ex80/build/bridge.so").exists():
            print("+ Run just cc-bridge first.")
            return True
        env = dict(os.environ, PYTHONPATH="build/deps:../ex84")
        subprocess.run(
            [sys.executable, "boundaries.py", line[7:]],
            cwd=ROOT / "ex80",
            env=env,
            check=True,
        )
        return True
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
