import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
import numpy as np
from soundings import lift, content, save, compare, dev, solve

a = lift(12)
b = a.copy()
b[content] = np.random.default_rng(97).permutation(b[content])
save(
    **compare(
        dev,
        dict(
            unit=lambda p, h: solve(p, h, a),
            strong=lambda p, h: solve(p, h, a, 4),
            shuffled=lambda p, h: solve(p, h, b),
        ),
    )
)
