#!/usr/bin/env python3
"""Browse paired generations without loading the checkpoint."""
import json
from pathlib import Path
import sys

data = json.loads(Path(__file__).with_name("results.json").read_text())
print("+ /scores   /list   1–24   /exit")
for line in sys.stdin:
    cmd = line.strip()
    if cmd == "/exit":
        break
    if cmd == "/scores":
        for key, value in data["held_bits"].items():
            print(f"+ {key:10} {value:.6f} bits/token")
        print("+ Fresh margins", data["margins"])
    elif cmd == "/list":
        for index, row in enumerate(data["samples"], 1):
            print("+", index, row["seed"], row["prompt"])
    elif cmd.isdecimal() and 1 <= int(cmd) <= len(data["samples"]):
        row = data["samples"][int(cmd) - 1]
        for name, text in row["draws"].items():
            print(f"+ {name} · {row['seed']}")
            print(text)
    else:
        print("+ /scores   /list   1–24   /exit")
