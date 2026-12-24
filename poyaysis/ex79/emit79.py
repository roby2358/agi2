"""Evaluate every fixed projection offline. Serialize only rules and responses."""

from pathlib import Path
import torch
import numpy as np
from prepare import rms_norm


def export(m, rules):
    with Path("build/program").open("wb") as f:

        def write(x):
            x.contiguous().numpy().astype("<f8", copy=False).tofile(f)

        def score(name, h):
            q, k = [h @ m.W[name + "." + s].T for s in "qk"]
            for part in (slice(0, 64), slice(64, 128)):
                write((q[:, part] @ k[:, part].T) / (128**0.5))

        write(m.embed)
        write(m.W["bias"])
        for i in range(3):
            write(m.W[f"position.{i}"])
        for key in ("ff0", "attention", "ff1", "final"):
            write(rules[key].nodes)
        for key in ("ff0", "ff1"):
            write(rules[key].table)
        for layer, h in enumerate((rms_norm(m.embed), rules["attention"].table)):
            for i in range(2):
                name = f"layers.{layer}.heads.{i}"
                score(name, h)
                write((h @ m.W[name + ".v"].T) @ m.W[name + ".o"].T)
        final = rules["final"].table
        score("pointer", final)
        write(final @ m.unembed.T)
