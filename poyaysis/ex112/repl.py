#!/usr/bin/env -S uv run --locked python
"""Show an exact minimum-length witness."""
from oracle import ACTIONS, END, bfs, step

print("+ Enter holder, permission mask, pledge, target, budget. Use /help or /exit.")
while True:
    try:
        line = input("> ").strip()
    except EOFError:
        break
    if line == "/exit":
        break
    if line == "/help":
        print(
            "+ Holder 0 none, 1 Mara, 2 Lina. Permission 0 neither, 1 Mara, 2 Lina, 3 both. Pledge 0/1. Target 1/2. Budget 1–4."
        )
        continue
    try:
        h, p, o, i, k = map(int, line.split())
        if (
            h not in range(3)
            or p not in range(4)
            or o not in (0, 1)
            or (not h and o)
            or i not in (1, 2)
            or k not in range(1, 5)
        ):
            raise ValueError
    except ValueError:
        print("+ Invalid state. Try /help.")
        continue
    s = (h, p, bool(o))
    plan = bfs(s, END[i - 1], ACTIONS)
    print(
        "+", "Reachable" if len(plan) <= k else "Outside budget", "· shortest witness"
    )
    for a in plan:
        s = step(s, a)
        print("+", a, "→", s)
