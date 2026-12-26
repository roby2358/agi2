#!/usr/bin/env python3
"""Inspect the saved transfers, or uncover an exact construction in the local registry."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELP = "Enter 1–10, /scores, /remove, /frames, a frame such as the _ of the, or /quit."


def show(row):
    print("+", row["frame"], "←", ", ".join(row["fillers"]))
    print("+", row["source"], "shares", repr(row["shared"]))
    print(
        "+",
        row["proposed"],
        f"({row['options']} candidates, defect {row['error']:.4f})",
    )


def main():
    r = json.loads((ROOT / "results.json").read_text())
    path = ROOT / "build" / "registry.json"
    registry = json.loads(path.read_text()) if path.exists() else {}
    print("+", HELP)
    while True:
        try:
            s = input("> ").strip().lower()
        except EOFError:
            break
        if s == "/quit":
            break
        if s == "/scores":
            h = r["held"]
            print("+             pair wins   first of 32")
            for i, key in enumerate(h["order"]):
                x = h["scores"]["mean"]
                print(f"+ {key:11} {x[i]:8.2%} {x[i+4]:12.2%}")
        elif s == "/remove":
            for row in r["popular_removal"]:
                print(
                    "+",
                    row["pattern"],
                    row["frames"],
                    "frames,",
                    row["fillers"],
                    "fillers",
                )
        elif s in {str(i + 1) for i in range(len(r["transfers"]))}:
            show(r["transfers"][int(s) - 1])
        elif s == "/frames":
            for i, row in enumerate(r["transfers"], 1):
                print("+", i, row["frame"])
        elif "_" in s:
            if not registry:
                print("+ Run just cc-run to build the local registry.")
            elif s in registry:
                item = registry[s]
                print(
                    "+",
                    item["poems"],
                    "poems,",
                    len(item["fillers"]),
                    "fillers.",
                    ", ".join(item["fillers"][:20]),
                )
            else:
                print("+ No exact frame. Try /frames.")
        else:
            print("+", HELP)


if __name__ == "__main__":
    main()
