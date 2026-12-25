#!/usr/bin/env python3
"""Inspect the saved identity lists and comparisons."""
import json
from pathlib import Path

r = json.loads(Path(__file__).with_name("results.json").read_text())
help_text = "/scores  /balanced  /roles [policy]  /char 雨  /quit"


def scores(data):
    print("+ Positions", data["counts"])
    print(
        "+ Policy       All     Miss     Both  Miss TV  Extra QK  Full VO   Mass  Miss gain and paired 95% interval (points)"
    )
    for name, row in data["scores"].items():
        t = row["traffic"]
        diff, lo, hi = [100 * x for x in row["gain"]]
        print(
            f"+ {name:10} {row['all']['top']:7.2%} {row['miss']['top']:7.2%} {row['both']['top']:7.2%} {row['miss']['tv']:8.4f} {t['extra_scores']:8.1%} {t['exact_values']:8.1%} {t['mass']:7.1%}  {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        )


def roles(name):
    if name not in r["roles"]:
        print("+ Try", *r["roles"])
        return
    for code, label in enumerate(("group", "address only", "retrieve only", "both")):
        chars = [c for c, x in zip(r["vocab"], r["roles"][name]) if x == code]
        print("+", label, len(chars), repr("".join(chars)) if len(chars) <= 64 else "")


def main():
    print("+", help_text)
    while True:
        try:
            cmd, _, arg = input("> ").strip().partition(" ")
        except EOFError:
            break
        if cmd == "/quit":
            break
        if cmd in ("/scores", "/balanced"):
            scores(r["poems" if cmd == "/scores" else "balanced"])
        elif cmd == "/roles":
            roles(arg or "split32")
        elif cmd == "/char" and arg in r["vocab"]:
            mask = r["roles"]["split32"][r["vocab"].index(arg)]
            print(
                "+",
                arg,
                "addressing:",
                "SELF" if mask & 1 else "group unless partner or pair overrides",
                " | retrieval:",
                "SELF" if mask & 2 else "group + rank 8",
            )
        else:
            print("+", help_text)


if __name__ == "__main__":
    main()
