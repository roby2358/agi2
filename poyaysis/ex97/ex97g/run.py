import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
from soundings import association, contrast, save, V, content, held

joint, freq, _, n = association(1)
save(
    vocabulary=V,
    content=int(content.sum()),
    lines=n,
    poems=len(held),
    raw=contrast(joint, held[: len(held) // 2]),
)
