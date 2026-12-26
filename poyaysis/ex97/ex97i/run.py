import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex97g"))
import numpy as np
from soundings import lift, groups, normalize, contrast, dev, save

p = normalize(lift(12))


def measure(shuffle):
    f = groups(shuffle)
    counts = np.maximum(1, f.toarray().sum(0))
    left = p @ f
    q = (f.T @ left) / counts[:, None]
    right = f @ q
    return dict(
        defect=np.linalg.norm(left - right) / np.linalg.norm(left),
        retrieval=contrast((right / counts) @ f.T, dev),
    )


save(direct=contrast(p, dev), groups=measure(False), shuffled=measure(True))
