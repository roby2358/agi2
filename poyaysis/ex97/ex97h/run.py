import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
from soundings import contrast, lift, dev, save

save(**{str(w): contrast(lift(w), dev) for w in (1, 4, 12)})
