import hashlib
import sys
from pathlib import Path

import numpy as np

from compiler import compile_rows, split, words

from .parts import BUILD, generate


def build(path):
    sentences = generate()
    rows, held = split(path)
    calibration, train = rows[: len(held)], rows[len(held) :]
    extra = [words(s) for s in sentences]
    print(len(extra), sum(map(len, extra)), sum(map(len, train)), flush=True)
    digest = hashlib.sha256(
        path.read_bytes() + (BUILD / "grounding.txt").read_bytes()
    ).hexdigest()
    bank = compile_rows(train + extra, calibration, digest)
    np.savez(BUILD / "weights.npz", **bank)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    build(path)
    from .report import compare

    compare(path)
