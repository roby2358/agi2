#!/usr/bin/env -S uv run --locked python
"""Inspect saved comparisons without compiling the C simulator."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SECTIONS = {
    "/themes": ("association", ["attraction", "exclusion", "contrast"]),
    "/alignment": ("alignment", ["aligned", "broken", "gap"]),
    "/edits": (
        "interventions",
        ["transfer_matched", "transfer_wrong", "removal_matched", "removal_wrong"],
    ),
    "/cues": (
        "selection",
        [
            "one_balance",
            "two_balance",
            "three_balance",
            "switch_balance",
            "opposite_balance",
            "three_specific",
        ],
    ),
    "/repeat": (
        "repetition",
        ["varied_echo", "repeat_echo", "varied_trigrams", "repeat_trigrams"],
    ),
}


def show(data, section, fields):
    print("+ Measure                       " + " ".join(f"{name:>16}" for name in data))
    for field in fields:
        cells = []
        for row in data.values():
            x = row[section][field]["mean"]
            cells.append(
                f"{x:.2%}" if isinstance(x, float) else " ".join(f"{n:+.4f}" for n in x)
            )
        print(f"+ {field:29}" + " ".join(f"{c:>16}" for c in cells))


def show_command(cmd):
    data = json.loads((ROOT / "results.json").read_text())
    moon = json.loads((ROOT / "moon.json").read_text())
    if cmd in SECTIONS:
        show(data, *SECTIONS[cmd])
    elif cmd in ("/ablate", "/before"):
        source = "before_guard.json" if cmd == "/before" else "ablation.json"
        arms = json.loads((ROOT / source).read_text())
        show({k: {"repetition": v} for k, v in arms.items()}, *SECTIONS["/repeat"])
    elif cmd == "/moon":
        show(moon, "moon", ["night", "day", "other", "contrast"])
    elif cmd == "/pairs":
        for i, name in enumerate(["春冬", "琴樹", "娘雨", "手紅", "舟星", "愛酒"]):
            print(
                "+",
                name,
                *(
                    f"{key} {row['association']['contrast']['by_group'][i][0]:+.4f}"
                    for key, row in data.items()
                ),
            )
    else:
        print(
            "+ /themes /pairs /alignment /edits /cues /repeat /ablate /before /moon /quit"
        )
        print(
            "+ Positive exclusion means the rival loses probability. Positive balance favors the initial theme."
        )


def main():
    print("+ ex80b · same clause / next clause · /help")
    for cmd in iter(lambda: input("> " if sys.stdin.isatty() else ""), "/quit"):
        show_command(cmd)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        pass
