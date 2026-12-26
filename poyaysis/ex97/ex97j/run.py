import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
import numpy as np
from soundings import matched, lift, normalize, contrast, save, dev

a = lift(12)
b = normalize(a) @ normalize(a)
wins = []
for c, f, other in matched(dev):
    left, right = [[i for i in side if not a[c, i].any()] for side in (f, other)]
    if left and right:
        wins.append(np.sign(b[np.ix_(c, left)].mean() - b[np.ix_(c, right)].mean()))
save(two_steps=contrast(b, dev), unseen_n=len(wins), unseen_win=(1 + np.mean(wins)) / 2)
