#!/usr/bin/env -S uv run --locked python
"""Inspect committed results without loading Torch."""
import json
from pathlib import Path
import sys


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text())


def display(label, values):
    print("+", label, " ".join(f"{v:+.4f}" for v in values))


def show_command(command):
    data = read("results")
    coords = read("coordinates")
    key, _, arg = command.strip().partition(" ")
    if key == "/groups" and arg:
        for i, chars in coords.items():
            if arg == i or arg in chars:
                print("+", i, chars.replace("\n", "↵"))
    elif key in ("/effects", "/writes", "/alignment"):
        print("+ Same clause · next clause (change in log odds)")
        if key == "/alignment":
            for name, values in read("alignment").items():
                if name != "shifts":
                    display(name, values["mean"])
        else:
            for name, row in data["effects"].items():
                if (key == "/writes" and name.endswith("_loss")) or (
                    key == "/effects" and not name.startswith(("FF", "L"))
                ):
                    display(name, row["mean"])
    elif key == "/pairs":
        for pair, values in zip(data["pairs"], data["effects"]["intact"]["pairs"]):
            display(" / ".join(pair), values)
    elif key == "/persistence":
        print("+ Four windows of six generated characters")
        for name, values in read("persistence").items():
            display(name, values["mean"])
    else:
        print(
            "+ /groups 琴   /groups 26   /pairs   /effects   /writes   /alignment   /persistence   /quit"
        )


def main():
    print("+ Daughter descriptors · /help")
    for command in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/quit"):
        show_command(command)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
