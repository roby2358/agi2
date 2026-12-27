#!/usr/bin/env python3
"""Explore saved head interventions and individual routes."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "results.json").read_text())
relay = json.loads((ROOT / "relay.json").read_text())
heads = ["L0H0", "L0H1", "L1H0", "L1H1"]


def show_scores(scores):
    print(f"Intact log-odds contrast {scores['intact']:+.5f}")
    print("Loss     Write     Attention     Value       Cue    Other")
    for h in heads:
        print(
            h,
            *(
                f"{scores[h+'.'+k]:+10.5f}"
                for k in ["write", "attention", "value", "cue", "other"]
            ),
        )
    for name in ["FF0", "FF1", "L0.both", "L1.both", "both_layers"]:
        print(f"{name:12} {scores[name]:+.5f}")


def show(command, group):
    if command in ("/scores", "/disjoint"):
        summary = group["disjoint" if command == "/disjoint" else "all"]
        show_scores(
            dict(
                intact=summary["intact"][0],
                **{k: v[0] for k, v in summary["loss"].items()},
            )
        )
    elif command == "/pairs":
        print(" ".join(group["pairs"]))
    elif command in group["pairs"]:
        r = group["pairs"][command]
        show_scores({k: r["intact"] - v if k != "intact" else v for k, v in r.items()})
    else:
        print(
            "/scores /disjoint /relay /pairs /exit · enter a pair or choose poems, letters, stop"
        )


def routes(setting):
    scores = relay[setting]["loss"]
    print("Loss             Cue       Next      Last       All")
    for i in range(2):
        for j in range(2):
            print(
                f"L0H{i} → L1H{j}",
                *(
                    f"{scores[str(i)+str(j)+'.'+k][0]:+9.5f}"
                    for k in ["0", "1", "2", "all"]
                ),
            )


if __name__ == "__main__":
    setting = "poems"
    print("Positive loss means the intervention weakened the echo.")
    if sys.stdin.isatty():
        show("/help", data[setting])
    while True:
        try:
            cmd = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if cmd == "/exit":
            break
        if cmd in data:
            setting = cmd
            print("Background", setting)
        elif cmd == "/relay":
            routes(setting)
        else:
            show(cmd, data[setting])
