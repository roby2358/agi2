"""Native 128-position Boolean implementation, called once per NDJSON batch."""

import ctypes as c
from pathlib import Path


class Packed:
    def __init__(self, library):
        lib = c.CDLL(str(Path(__file__).resolve().parent / "cache" / library))
        self.native = lib.packed
        self.native.argtypes = [
            c.c_char_p,
            c.c_size_t,
            c.POINTER(c.c_uint32),
            c.POINTER(c.c_ubyte),
        ]
        self.native.restype = c.c_int
        self.counts = (c.c_uint32 * 2)()
        self.rows = (c.c_ubyte * 64)()

    def __call__(self, data):
        self.size = self.native(data, len(data), self.counts, self.rows)
        if self.size < 1:
            raise ValueError("Expected 1–64 valid records of at most 128 bytes")
        return tuple(self.counts)
