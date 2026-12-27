#!/usr/bin/env python3
"""Inspect the saved matched-host effects and relay interventions."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "results.json").read_text())


def show(group, cmd):
    if cmd == "/themes":
        themes = json.loads((ROOT / "themes.json").read_text())
        for k, row in themes["rows"].items():
            print(
                f"{k} intact {row['intact']:+.4f}   local relay loss {row['loss']['00.1']:+.4f}"
            )
    elif cmd == "/scores":
        for name, row in data.items():
            print(f"{name}   {len(row['rows'])} pairs")
            for label, ci in [
                ("intact", row["ci"]),
                ("local relay", row["losses"]["00.1"]["ci"]),
            ]:
                m, lo, hi = ci
                print(f"  {label:12} {m:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    elif cmd == "/pairs":
        print(" ".join(group["rows"]))
    elif cmd in group["rows"]:
        r = group["rows"][cmd]
        print(cmd, *group["targets"][cmd])
        print(f"Intact {r['intact']:+.5f}")
        if "host0" in r:
            print("Hosts", *(f"{c} {r['host'+str(i)]:+.4f}" for i, c in enumerate(cmd)))
        for key in ("00.1", "01.1", "10.1", "11.1"):
            print(f"L0H{key[0]} → L1H{key[1]} via B   loss {r['intact']-r[key]:+.5f}")
    elif cmd == "/heads" and "L0H0.write" in group["losses"]:
        for head in ("L0H0", "L0H1", "L1H0", "L1H1"):
            print(
                head,
                *(
                    f"{op} {group['losses'][head+'.'+op]['ci'][0]:+.4f}"
                    for op in ["write", "attention", "value"]
                ),
            )
    else:
        print(
            "/scores /pairs /themes /heads /exit · choose poems, letters, stop or geometry, then enter a pair"
        )


if __name__ == "__main__":
    group = data["poems"]
    print(
        "Log odds · positive intact favors donor associates. Positive loss means patching weakens it."
    )
    if sys.stdin.isatty():
        show(group, "/help")
    while True:
        try:
            cmd = input("> " if sys.stdin.isatty() else "").strip()
        except EOFError:
            break
        if cmd == "/exit":
            break
        if cmd in data:
            group = data[cmd]
            print("Background or test", cmd)
        else:
            show(group, cmd)
