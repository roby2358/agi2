#!/usr/bin/env python3
import sys, json
from pathlib import Path

r = json.loads(Path(__file__).with_name("results.json").read_text())
helptext = "+ /song, /roles, /axis 1–24, /quit"
print(helptext)
for line in sys.stdin:
    s = line.strip()
    if s == "/quit":
        break
    if s == "/song":
        for row in r["song"]:
            print("+", row["text"])
            for label, v in zip(["intact", "axis 3 removed"], row["votes"]):
                print(
                    "+ %s  top %s  唱 %.2f%%  聽 %.2f%%"
                    % (label, v["top"], *[100 * x for x in v["sing_hear"]])
                )
    elif s == "/roles":
        for i, role in enumerate(r["roles"]):
            print(
                "+ partner %s speaker %s   也 %+.4f   又 %+.4f"
                % (*role, r["也"]["by_role"][i], r["又"]["by_role"][i])
            )
    elif s.startswith("/axis ") and s[6:].isdigit() and 1 <= int(s[6:]) <= 24:
        i = int(s[6:]) - 1
        for cue in "也又":
            x = r[cue]
            print(
                "+ %s  partner later %+.4f   earlier %+.4f   positive pairs %d/66"
                % (cue, *[o[i] for o in x["by_order"]], x["positive"][i])
            )
    else:
        print(helptext)
