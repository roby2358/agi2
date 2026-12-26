#!/usr/bin/env python3
"""Inspect the saved partitions without rebuilding the corpus."""
import json
from pathlib import Path

HELP = "Enter four, next, content, scores, /equal, /counts or /quit."


def main():
    r = json.loads(Path(__file__).with_name("results.json").read_text())
    equal = False
    print("+", HELP)
    while True:
        try:
            s = input("> ").strip()
        except EOFError:
            break
        if s == "/quit":
            break
        if s in ("/equal", "/counts"):
            equal = s == "/equal"
            print("+ Equal cue weights" if equal else "+ Corpus frequency weights")
        elif s in r["groups"]:
            groups = r["equal"][s]["groups"] if equal else r["groups"][s]
            for i, g in enumerate(groups, 1):
                print("+", i, *g)
        elif s == "four":
            print("+ sense = hear/heard, tense = hear/see, cross = hear/saw")
            for k, panel in r["quartet"].items():
                costs = r["sensitivity"][k]["equal_loss"] if equal else panel["loss"]
                print(
                    "+",
                    k,
                    "bits lost",
                    *(f"{name} {v:.4f}" for name, v in costs.items()),
                )
        elif s == "scores":
            print("+ Held bits per target (lower is better)")
            for k, x in r["evaluation"].items():
                if equal:
                    x = r["equal"][k]["scores"]
                print(
                    "+", k, *(f"{name} {v:.3f}" for name, v in x["all"]["bits"].items())
                )
        else:
            print("+", HELP)


if __name__ == "__main__":
    main()
