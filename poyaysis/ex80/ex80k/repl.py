#!/usr/bin/env python3
"""Explore saved component swaps without loading the checkpoint."""
from pathlib import Path
import json

data = json.loads(Path(__file__).with_name("results.json").read_text())
help_text = "Enter all, letter, other, 1–10 for a pair, or /quit."
print("+", help_text)
while True:
    try:
        s = input("> ").strip()
    except EOFError:
        break
    if s == "/quit":
        break
    if s in data["panels"]:
        panel = data["panels"][s]
        print("+", panel["pairs"], "pairs")
        print("+ arm                 KL bits    agreement   entropy bits")
        for name, v in panel["arms"].items():
            print(
                f"+ {name:18} {v['kl_bits']:7.3f} {v['agreement']:11.2%} {v['entropy_bits']:12.3f}"
            )
    elif s in [str(i + 1) for i in range(len(data["examples"]))]:
        r = data["examples"][int(s) - 1]
        print("+ log odds", r["choices"][0], "over", r["choices"][1])
        for p in r["prefixes"]:
            print("+", p["text"])
            print("+", " ".join(f"{k} {v:+.3f}" for k, v in p.items() if k != "text"))
    else:
        print("+", help_text)
