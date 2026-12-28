#!/usr/bin/env python3
"""Inspect saved recognition rates without rebuilding the corpus."""

import json
from pathlib import Path
import sys

ranks = json.loads(Path(__file__).with_name("results.json").read_text())["ranks"]
print("+ Enter a rank, /all, /help or /exit")
for line in iter(lambda: sys.stdin.readline(), ""):
    cmd = line.strip()
    if cmd == "/exit":
        break
    if cmd not in ranks and cmd != "/all":
        print("+ Ranks", *ranks, "· /all · /exit")
        continue
    print(
        "+ rank  TV   direction random  unseen direct shrunk-cos PPMI-cos (last four unseen)"
    )
    for k, r in ranks.items():
        if cmd in (k, "/all"):
            metrics = [r["direction"], r["random"]["head"]["mean"]] + [
                r["unseen"][key]["mean"]
                for key in ("head", "direct", "shrunk_cos", "ppmi_cos")
            ]
            print("+", k, round(r["tv"]["head"], 4), *[f"{v:.2%}" for v in metrics])
