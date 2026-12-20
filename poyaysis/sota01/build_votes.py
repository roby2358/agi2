"""Offline sparse cosine top-16 compilation. Run via ex37/run.sh."""

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ex37"))
from experiment import compile_space, top


def build():
    words, x, _ = compile_space(10000)
    ids = []
    weights = []
    for start in range(0, len(words), 128):
        q = np.arange(start, min(start + 128, len(words)))
        scores = (x[q] @ x.T).toarray()
        neighbors = top(scores, q, 16)
        ids.append(neighbors)
        weights.append(np.take_along_axis(scores, neighbors, axis=1))
    np.savez_compressed(
        HERE / "votes.npz",
        words=words,
        ids=np.vstack(ids).astype("uint16"),
        weights=np.vstack(weights),
    )


if __name__ == "__main__":
    build()
