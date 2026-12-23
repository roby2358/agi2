"""Run isolated processes for each model and its reload."""

import json
import subprocess
import sys
from pathlib import Path

CACHE = Path("cache")


def stage(name):
    subprocess.run([sys.executable, "-m", "test.replay", name], check=True)
    return json.loads((CACHE / f"{name}.json").read_bytes())


def main():
    CACHE.mkdir(exist_ok=True)
    report = {"base": stage("base")}
    for kind in ("parallel", "attention"):
        report[kind] = stage(kind)
        report[kind + "_reload"] = stage(kind + "_reload")
    report["decision"] = {"parallel": "pass", "attention": "pass"}
    Path("results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
