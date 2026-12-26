#!/usr/bin/env python3
import json
from pathlib import Path

r = json.loads(Path(__file__).with_name("results.json").read_text())
print("+ Enter merges, binary, reference or /quit. All losses in bits.")
while True:
    try:
        s = input("> ").strip()
    except EOFError:
        break
    if s == "/quit":
        break
    if s == "merges":
        print("+ merge          paths  identity  sense    vocabulary    CE")
        for name, v in r["merges"].items():
            print(
                f"+ {name:12} {v['path_kl']:7.4f} {v['identity']:8.4f} {v['sense']:8.4f} {v['vocabulary']:9.5f} {v['attention_ce']:9.5f}"
            )
    elif s == "binary":
        for k, v in r["binary_kl"].items():
            print("+", k, round(v, 5))
    elif s == "reference":
        for row in r["reference"]:
            print("+", *(round(v, 4) for v in row))
