#!/usr/bin/env python3
import sys, json
from pathlib import Path

r = json.loads(Path(__file__).with_name("results.json").read_text())
helptext = "+ Enter L0H0, L0H1, L1H0, L1H1, /pairs or /quit"
print(helptext)
for line in sys.stdin:
    s = line.strip().upper()
    if s == "/QUIT":
        break
    if s == "/PAIRS":
        for pair, err in zip(r["pairs"], r["effects"]["L0H1_separate"]["pair_mae"]):
            print("+", *pair, "L0H1 separate MAE %.5f %.5f" % tuple(err))
    elif s in r["heads"]:
        print("+", s, "   write error   cue MAE   next MAE")
        for arm, err in r["heads"][s]["error"].items():
            print(
                "+ %-11s %.5f    %.5f   %.5f"
                % (arm, err, *r["effects"][s + "_" + arm]["mae"])
            )
    else:
        print(helptext)
