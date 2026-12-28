import hashlib
from pathlib import Path

import numpy as np

from compiler import BANDS, counts, encode, split, words
from experiments.grounding.parts import BUILD as GROUND

from .writer import reference, write

ROOT = Path(__file__).parent
BUILD = ROOT / "build"


def load(path):
    train, held = split(path)
    extra = (GROUND / "grounding.txt").read_bytes()
    with np.load(GROUND / "weights.npz") as data:
        bank = dict(data)
    assert hashlib.sha256(path.read_bytes() + extra).hexdigest() == bank["digest"]
    train = train[len(held) :] + [words(s) for s in extra.decode().splitlines()]
    return bank, encode(train, bank["terms"]), held


def prepare(path):
    bank, rows, _ = load(path)
    BUILD.mkdir(exist_ok=True)
    for pattern in ("factors/*.npy", "[0-9]*.npz", "digest"):
        for stale in BUILD.glob(pattern):
            stale.unlink()
    ref = reference(rows)
    print("supported", ref["supported"].sum(), len(ref["x"]), flush=True)
    np.savez(BUILD / "reference.npz", **ref)
    n = len(bank["terms"])
    for i, c in enumerate(write(bank, ref, rows)):
        print("write", i, c.sum(), np.count_nonzero(c), flush=True)
        np.save(BUILD / f"write{i}", c)
    for i, (a, b) in enumerate(BANDS):
        table = np.zeros((n, n))
        events = []
        for k in range(a, b + 1):
            c = counts(rows, n, k)
            events.append(c.sum())
            table += c / events[-1]
        np.save(BUILD / f"band{i}", table * np.mean(events))
    (BUILD / "digest").write_text(str(bank["digest"]))
