#!/usr/bin/env python3
"""Inspect local replay reports without requiring GPU access."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def report(command):
    if command not in ("/scores", "/samples", "/registry"):
        yield "/scores compares replay hits · /registry shows discovery · /samples shows penalized D · /quit exits"
        return
    for path in sorted([*HERE.glob("cpu*.json"), *HERE.glob("cuda*.json")]):
        data = json.loads(path.read_text())
        run = data["runs"][-1]
        yield path.stem + " · " + data["env"].get("gpu", "CPU check")
        if data["env"]["args"].get("corpus") == "moby":
            if command == "/scores":
                yield f"{run['transitions']:,} training transitions, no held-out set"
            elif command == "/registry":
                yield str(run["registry"])
            else:
                yield from run["penalized"]
        elif command == "/scores":
            for name, (one, five) in run["rebuilt"].items():
                diff = run["rebuilt_differences"][name]
                yield f"{name:4} {one / 20587:8.3%} {five / 20587:8.3%}   changed winners {diff['winners']}, changed top-five sets {diff['sets']}"
        elif command == "/registry":
            yield f"{run['registry']} · {run['aligned_columns']}/128 aligned directions"
        else:
            yield from run["penalized"]


if __name__ == "__main__":
    print("+ Saved sota runs. Type /help.")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if not sys.stdin.isatty():
            print(">", line)
        if line == "/quit":
            break
        for msg in report(line):
            print("+", msg.replace("\n", "\n+ "))
