import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
import numpy as np
from soundings import lift, content, save, compare, dev, solve, recurrent

a = lift(12)
b = a.copy()
b[content] = np.random.default_rng(97).permutation(b[content])
save(
    **compare(
        dev,
        dict(
            single=lambda p, h: solve(p, h, a, 4),
            three=lambda p, h: recurrent(p, h, a),
            six=lambda p, h: recurrent(p, h, a, 6),
            shuffled=lambda p, h: solve(p, h, b, 4),
        ),
    )
)
