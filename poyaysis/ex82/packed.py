"""Fixed-width signed prototypes, followed by sign and index per block."""

import numpy as np


def pack(values, width):
    shifts = np.arange(width)
    return np.packbits((values.reshape(-1, 1) >> shifts) & 1).tobytes()


def unpack(blob, width):
    bits = np.unpackbits(np.frombuffer(blob, dtype="u1")).reshape(-1, width)
    return bits @ (1 << np.arange(width))


def encode(book, indices, negative):
    width = (len(book) - 1).bit_length()
    return pack(book.astype(int) + 3, 3) + pack(indices * 2 + negative, width + 1)


def decode(blob, width, count):
    size = width * count * 3 // 8
    book = unpack(blob[:size], 3).reshape(count, width) - 3
    codes = unpack(blob[size:], (count - 1).bit_length() + 1)
    return (book[codes // 2] * (1 - 2 * (codes % 2))[:, None]).astype("i1")
