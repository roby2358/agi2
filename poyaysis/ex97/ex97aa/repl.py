#!/usr/bin/env python3
"""Read the saved semantic probe results."""
import json
from pathlib import Path
import sys

data = json.loads(Path(__file__).with_name("results.json").read_text())
by_rank = {
    int(k): [row for row in data["rows"] if row["rank"] == int(k)]
    for k in data["controls"]
}
rows = by_rank[8]
print("+ /ranks   /rank 8   /scores   /groups   /pieces   father   /exit")
for line in sys.stdin:
    cmd = line.strip().lower()
    if cmd == "/exit":
        break
    if cmd == "/ranks":
        print("+ Rank · margin 1 → 1–5 · shuffled range · peer recall 1 → 1–5")
        for rank, panel in by_rank.items():
            a, b = panel[0], panel[-1]
            c = [s[0] for s in data["controls"][str(rank)]]
            print(
                f"+ {rank:2}   {a['margin']:.4f} → {b['margin']:.4f}   {min(c):.4f}–{max(c):.4f}   {a['recall10']:.1%} → {b['recall10']:.1%}"
            )
    elif cmd.startswith("/rank "):
        arg = cmd.partition(" ")[2]
        if arg not in data["controls"]:
            print("+ Available ranks", *by_rank)
            continue
        rows = by_rank[int(arg)]
        print("+ Rank", arg)
    elif cmd == "/scores":
        print("+ Width · margin · boundary · held bits")
        for r in rows:
            print(
                f"+ 1–{r['width']}   {r['margin']:.4f}   {r['boundary']['balanced']:.2%}   {r['bits']:.4f}"
            )
    elif cmd == "/groups":
        for name, score in rows[0]["groups"].items():
            names = [w for w in name.split() if w in rows[0]["neighbors"]]
            print(f"+ {score:.3f} → {rows[-1]['groups'][name]:.3f}", *names)
    elif cmd == "/pieces":
        print("+ Available pieces", *rows[0]["pieces"])
    elif cmd in rows[0]["pieces"]:
        for r in rows:
            print(f"+ 1–{r['width']}", *r["pieces"][cmd])
    elif cmd in rows[0]["neighbors"]:
        for r in rows:
            print(f"+ 1–{r['width']}", *r["neighbors"][cmd])
    else:
        print("+ /groups lists available words.")
