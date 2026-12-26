#!/usr/bin/env python3
"""Inspect the saved comparison without recomputing the SVDs."""
import json
from pathlib import Path
import sys

data = json.loads(Path(__file__).with_name("results.json").read_text())
print("+ /scores   /late   /exit")
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "/exit":
        break
    if cmd == "/scores":
        print("+ Head             Mean TV    Held bits")
        for name, row in data["scores"].items():
            print(f"+ {name:<16} {row['mean_tv']:.4f}     {row['held_bits']:.4f}")
        for method, distance in data["order_by_method"].items():
            print(f"+ Forward vs reverse TV · {method} {distance:.4f}")
    elif cmd == "/late":
        print("+ Retained strengths, early and late")
        for name, (a, b) in data["late"].items():
            print(f"+ {name:<16} {a:g}  {b:g}")
    else:
        print("+ /scores   /late   /exit")
