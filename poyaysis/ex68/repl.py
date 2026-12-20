#!/usr/bin/env python3
"""Explore the recorded removal maps and guided searches."""

import json
import sys
from pathlib import Path

DATA = json.loads(Path(__file__).with_name("results.json").read_text())
ACTIONS = ("leads", "manages", "belongs", "issues")


def label(mask):
    return " + ".join(a for i, a in enumerate(ACTIONS) if mask & (1 << i)) or "none"


def show(data, line):
    cmd, *args = line.lower().split()
    if cmd == "/remove":
        if not args or not set(args) <= set(ACTIONS):
            print("+ Choose one or more of", *ACTIONS)
            return
        end = 15 - sum(1 << ACTIONS.index(a) for a in set(args))
        d = data["algebra"]
        row = next(r for r in d["maps"] if r["start"] == 15 and r["end"] == end)
        print(
            f"+ Keeping {label(end)}. Roles {d['ranks'][15]} → {d['ranks'][end]}. Newly merged pairs {len(row['merged'])}."
        )
        print("+ R (rows are new roles, columns are old roles)")
        for r in row["R"]:
            print("+", *r)
        c = d["classes"][end]
        same = c[d["names"].index("governor 1")] == c[d["names"].index("kingdom")]
        print("+ Governor and kingdom", "merge." if same else "remain distinct.")
    elif cmd in ("/action", "/targets"):
        if not set(args) <= set(ACTIONS[:3]):
            print("+ Start with any of leads, manages, belongs. Issues stays hidden.")
            return
        start = sum(1 << ACTIONS.index(a) for a in set(args))
        trace = data[cmd[1:]][start]
        print("+ Retained evidence | action conflicts | target conflicts")
        for m in trace["path"]:
            a, t = trace["probes"][str(m)]
            print(f"+ {label(m)} | {a} | {t}")
        print(
            "+ Goal reached."
            if trace["resolved"]
            else "+ Stalled. Exhaustive search also found no solution."
        )
        answer = trace["scores"]["chief physician 1"]
        print(
            "+ Chief physician 1 has",
            answer["count"],
            "candidates including",
            len(answer["documents"]),
            "documents.",
        )
        print("+", ", ".join(answer["candidates"]))
    else:
        print(
            "+ /remove VERBS · /action [VERBS] · /targets [VERBS] · /chain · /flat · /quit"
        )
        print(
            "+ Remove verbs from all four, or start refinement with the verbs you name."
        )
        print(
            "+ Verbs are leads, manages, belongs and issues. Refinement hides issues."
        )
        print(
            "+ /action checks successor agreement. /targets also separates observed targets from non-targets."
        )


def chat():
    graph = "chain"
    print("+ ex68 · chain · /help")
    while True:
        try:
            line = input("> " if sys.stdin.isatty() else "").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if not sys.stdin.isatty():
            print(">", line)
        if line == "/quit":
            break
        if line in ("/chain", "/flat"):
            graph = line[1:]
            print("+ Graph", graph)
        else:
            show(DATA[graph], line)


if __name__ == "__main__":
    chat()
