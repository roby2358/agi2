#!/usr/bin/env python3
"""Read saved predictions and geometry without the simulator."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HELP = "/poems  /balanced  /gains  /help  /quit"


def show(command, source=ROOT / "results.json"):
    data = json.loads(source.read_text())
    if command == "/gains":
        print(
            "+ Change in top choice agreement on table misses, percentage points (95% interval)"
        )
        for corpus, report in data.items():
            for name, row in report["scores"].items():
                for control, (gain, lo, hi) in row.get("gain", {}).items():
                    print(
                        f"+ {corpus:9} {name:12} vs {control:12} {100*gain:+6.2f} [{100*lo:+6.2f}, {100*hi:+6.2f}]"
                    )
        return
    report = data[command[1:]]
    print("+ Positions", report["counts"])
    print(
        "+ Miss means the pair table failed. Both adds failure with layer 1 attention removed."
    )
    print(
        "+ Metrics after Both use table misses. Original compares writes to the original run."
    )
    print(
        "+ Model            All    Miss    Both     TV   NRMSE   Skill Capture Original skill"
    )
    for name, row in report["scores"].items():
        miss = row["miss"]
        line = " ".join(f'{row[k]["top"]:7.2%}' for k in ("all", "miss", "both"))
        metrics = ""
        if "local" in miss:
            metrics = " ".join(
                f'{miss["local"][k]:7.4f}' for k in ("nrmse", "skill", "capture")
            )
            metrics += f' {miss["original"]["skill"]:8.4f}'
        print(f'+ {name:12} {line} {miss["tv"]:.4f} {metrics}'.rstrip())


if __name__ == "__main__":
    print("+", HELP)
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line == "/quit":
            break
        if line in ("/poems", "/balanced", "/gains"):
            show(line)
        else:
            print("+", HELP)
