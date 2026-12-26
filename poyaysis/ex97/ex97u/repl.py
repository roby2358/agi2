#!/usr/bin/env python3
import json
from pathlib import Path

r = json.loads(Path(__file__).with_name("results.json").read_text())
print("+ birds, modal, rain, draws or /quit")
while True:
    try:
        s = input("> ").strip()
    except EOFError:
        break
    if s == "/quit":
        break
    if s == "draws":
        for x, y in zip(r["draws"]["heard"], r["draws"]["saw"]):
            if x["first"] != y["first"]:
                print("+ heard", x["text"], "\n+ saw", y["text"])
    elif s in r["panels"]:
        print("+ strict reversals of 24 in order", *r["arms"])
        for k, v in r["panels"][s].items():
            print("+", k, *v["reversals"])
