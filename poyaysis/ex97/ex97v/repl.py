#!/usr/bin/env python3
import json
from pathlib import Path

r = json.loads(Path(__file__).with_name("results.json").read_text())
print("+ Enter", *r["panels"], "or /quit")
while True:
    try:
        s = input("> ").strip()
    except EOFError:
        break
    if s == "/quit":
        break
    if s in r["panels"]:
        print("+ rule            relative error   mass   wins")
        for k, a in r["panels"][s].items():
            print(f"+ {k:16} {a['mean_error']:10.4f} {a['mass']:8.2%} {a['wins']:7.2%}")
