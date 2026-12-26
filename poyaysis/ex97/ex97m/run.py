import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
from soundings import lift, save, draws, solve

a = lift(12)
save(
    **draws(
        dict(future=lambda p, h, o: p, fuzzy=lambda p, h, o: solve(p, h[-24:], a, 4))
    )
)
