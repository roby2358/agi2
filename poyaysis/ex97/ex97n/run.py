import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
from soundings import lift, codec, OPENINGS, save, draws, anchored

a = lift(12)
other = {
    tuple([0] + codec.encode(s)): [0] + codec.encode(OPENINGS[(j + 4) % 8])
    for j, s in enumerate(OPENINGS)
}
save(
    **draws(
        dict(
            anchor=lambda p, h, o: anchored(p, h, a, o),
            rotated=lambda p, h, o: anchored(p, h, a, other[tuple(o)]),
        )
    )
)
