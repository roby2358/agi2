import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
import numpy as np
from collections import defaultdict
from soundings import lift, content, panel, confirm, base, solve, draws, save, bootstrap

a = lift(12)
b = a.copy()
b[content] = np.random.default_rng(97).permutation(b[content])
fresh = defaultdict(list)
all_rows = defaultdict(list)
for k, h, t in panel(confirm):
    p = base(h)
    q = solve(p, h, a, 4)
    refs = [p, solve(p, h, b, 4), solve(p, h[-4:], a, 4)]
    gains = [np.log2(q[t] / r[t]) for r in refs]
    all_rows[k].append(gains)
    if content[t] and t not in h:
        fresh[k].append(gains)
report = draws(
    dict(future=lambda p, h, o: p, fuzzy=lambda p, h, o: solve(p, h[-24:], a, 4)),
    8,
    971000,
    paired=True,
)
save(
    order=["future", "shuffled", "recent"],
    all=bootstrap(all_rows),
    fresh=bootstrap(fresh),
    draws=report,
)
