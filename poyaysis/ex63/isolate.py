"""Separate normalization and attention in the first structural layer."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("ex62", "ex60")]
from block import norm
from study import data, discover, heads


def measure(args):
    x, stories, v, seed = args
    rng = np.random.default_rng(seed)
    stream = [x[s if seed is None else rng.permutation(s)] for s in stories]
    result = {}
    for name, group in [
        ("norm_only", list(map(norm, stream))),
        ("attention_only", [h + heads(h, v) @ v.T / 12 for h in stream]),
    ]:
        r = discover(group)[0]
        result[name] = {
            "repeated": r["repeated"],
            "windows": r["repeated_windows"],
            "candidates": r["candidates"],
        }
    return result


if __name__ == "__main__":
    _, x, parts, _ = data(600)
    with np.load(HERE / "structural.npz") as f:
        v = f["heads"][0]
    seeds = [None, *range(610, 620)]
    with ProcessPoolExecutor(max_workers=3) as executor:
        results = list(executor.map(measure, [(x, parts[0], v, s) for s in seeds]))
    (HERE / "isolate.json").write_text(
        json.dumps(dict(zip(["intact", *seeds[1:]], results)), indent=2) + "\n"
    )
