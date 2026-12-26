import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
from soundings import lift, save, compare, dev, phrase, combined, draws

a = lift(12)
save(
    panel=compare(
        dev, dict(phrase=phrase, combined=lambda p, h: combined(p, h, a, h[1:5]))
    ),
    draws=draws(
        dict(
            phrase=lambda p, h, o: phrase(p, h),
            combined=lambda p, h, o: combined(p, h, a, o),
        )
    ),
)
