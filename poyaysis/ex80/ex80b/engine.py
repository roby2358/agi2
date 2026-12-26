"""Single-threaded adapter to Daughter's four C inference paths."""

from pathlib import Path
import ctypes as c
import numpy as np

ROOT = Path(__file__).resolve().parent
NAMES = ("exact", "corrected", "intertwined", "discrete")


def ptr(a):
    return None if a is None else a.ctypes.data


def tokens(ids):
    data = np.ascontiguousarray(ids, dtype=np.int32)
    if (
        data.ndim != 2
        or not 1 <= data.shape[1] <= 128
        or data.min() < 0
        or data.max() >= 384
    ):
        raise ValueError("Invalid token array")
    return data


class Engine:
    def __init__(self, name):
        self.mode = NAMES.index(name)
        self.flags = 3 if name == "discrete" else 0
        self.lib = c.CDLL(str(ROOT / "build/probe.so"))
        for f, ints, pointers in [
            (self.lib.configure, 1, 1),
            (self.lib.run_rows, 2, 3),
            (self.lib.intervene, 2, 4),
            (self.lib.rollout, 4, 3),
        ]:
            f.argtypes = [c.c_int] * ints + [c.c_void_p] * pointers
            f.restype = None
        self.lib.configure(self.mode, None)

    def embeddings(self, table):
        source = np.ascontiguousarray(table, dtype=float)
        if source.shape != (384, 128):
            raise ValueError("Expected a complete embedding table")
        self.lib.configure(self.mode, ptr(source))

    def forward(self, ids):
        x = tokens(ids)
        lp = np.empty((*x.shape, 384))
        h = np.empty((*x.shape, 128))
        self.lib.configure(self.mode, None)
        self.lib.run_rows(*x.shape, ptr(x), ptr(lp), ptr(h))
        return lp, h

    def patch(self, ids, delta):
        x = tokens(ids)
        state = np.empty((len(x), 128))
        lp = None
        if delta is not None:
            delta = np.ascontiguousarray(delta, dtype=float)
            if delta.shape != state.shape:
                raise ValueError("Expected one residual edit per prefix")
            lp = np.empty((len(x), 384))
        self.lib.configure(self.mode, None)
        self.lib.intervene(*x.shape, ptr(x), ptr(delta), ptr(state), ptr(lp))
        return state, lp

    def generate(self, ids, noise):
        x = tokens(ids)
        noise = np.ascontiguousarray(noise, dtype=float)
        if (
            noise.shape != (len(x), noise.shape[1], 384)
            or noise.shape[1] + x.shape[1] > 128
        ):
            raise ValueError("Invalid draw dimensions")
        seq = np.empty(noise.shape[:2], dtype=np.int32)
        self.lib.configure(self.mode, None)
        self.lib.rollout(
            *x.shape, seq.shape[1], self.flags, ptr(x), ptr(noise), ptr(seq)
        )
        return seq
