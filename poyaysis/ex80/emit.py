"""Compile signed base-16 contribution tables. All learned products are evaluated here."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, "../ex79")
from prepare import Daughter, rms_norm

m = Daughter.load("../ex76")
with Path("build/digits").open("wb") as f:

    def emit(x):
        x.contiguous().numpy().astype("<f8", copy=False).tofile(f)

    def digits(matrix):
        for j in range(128):
            for i in range(16):
                emit(matrix[:, j] * i)

    emit(m.embed)
    emit(m.W["bias"])
    for i in range(3):
        emit(m.W[f"position.{i}"])
    h = rms_norm(m.embed)
    for i in range(2):
        q, k, v, o = [m.W[f"layers.0.heads.{i}.{s}"] for s in "qkvo"]
        for sl in [slice(64), slice(64, 128)]:
            emit((h @ q.T)[:, sl] @ (h @ k.T)[:, sl].T / (128**0.5))
        emit(h @ v.T @ o.T)
    for l in range(2):
        for s in ["first", "second"]:
            digits(m.W[f"layers.{l}.{s}"])
    for i in range(2):
        q, k, v, o = [m.W[f"layers.1.heads.{i}.{s}"] for s in "qkvo"]
        for matrix in [q, k, o @ v]:
            digits(matrix)
    for s in "qk":
        digits(m.W["pointer." + s])
    digits(m.unembed)
