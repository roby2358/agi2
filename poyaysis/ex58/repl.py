#!/usr/bin/env python3
"""Explore the recorded sweep without NumPy."""
import json
from pathlib import Path
import sys

data = json.loads(Path(__file__).with_name("results.json").read_text())
verbs = ["leads", "manages", "belongs", "issues"]
help_text = """Enter retained verbs, e.g. leads manages, or none.
Use /both or /outgoing for evidence and /flat or /chain for membership.
Use /role manager or /pair unit document for minimal sets. /quit exits."""


def describe(sets):
    return " OR ".join(" + ".join(v for i, v in enumerate(verbs) if m & (1 << i))
                       or "nothing" for m in sets) or "impossible"


def main():
    graph, mode = "chain", "outgoing"
    print("+ chain, outgoing. Type /help for commands.")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip().lower()
        except EOFError:
            break
        if not sys.stdin.isatty():
            print(">", line)
        if line == "/quit":
            break
        if line in ("/both", "/outgoing", "/chain", "/flat"):
            if line in ("/both", "/outgoing"):
                mode = line[1:]
            else:
                graph = line[1:]
            print("+", graph, mode)
            continue
        result = data[graph + "-" + mode]
        words = line.split()
        if words and words[0] in ("/role", "/pair"):
            group = result[words[0][1:] + "s"].get(" / ".join(sorted(words[1:])))
            if group is None:
                print("+ No such full-model distinction. Roles:", ", ".join(result["roles"]))
            else:
                for key in ("keep", "remove"):
                    print("+", key, describe(group[key]["minimal"]))
            continue
        if line == "none":
            words = []
        elif not words or set(words) - set(verbs):
            print("+", help_text)
            continue
        test = result["tests"][sum(1 << verbs.index(v) for v in set(words))]
        print("+ Rank", test["rank"], "kernel dimension", test["kernel"])
        print("+ Merged roles:", ", ".join(test["new_merges"]) or "none beyond full model")
        if "transfer" in test:
            scores = test["transfer"]["scores"]
            answer = scores["chief physician 1"]
            if isinstance(answer, dict):
                answer = f'{answer["count"]} candidates: ' + ", ".join(answer["candidates"])
            print("+ Chief physician 1:", answer)
            print("+ Correct absences:", list(scores.values()).count("absent"), "of 12")


if __name__ == "__main__":
    main()
