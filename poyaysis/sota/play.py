#!/usr/bin/env python3
"""Run exported attention weights without the conversation, facts or search."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex14"))
from compiler import Frozen


def query(path, src, dst, role):
    with np.load(path, allow_pickle=False) as data:
        for key, (a, b, left, right, info) in json.loads(str(data["manifest"])).items():
            if (src, dst) != (a, b):
                continue
            w = {
                name[len(key) + 1 :]: data[name]
                for name in data.files
                if name.startswith(key + "_")
            }
            head = Frozen(w, info, [])
            x = np.eye(len(w["payload"]))[[left.index(role)]][None]
            scores = head.forward(x, np.array([[0]]), np.array([0]), hard=True)[0][
                0, : len(right)
            ]
            return sorted(
                [(round(float(v), 12), x) for v, x in zip(scores, right) if v > 1e-8],
                key=lambda pair: (-pair[0], pair[1]),
            )
    raise ValueError("No such compiled world pair.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["file", "source", "target", "role"]:
        parser.add_argument(arg)
    args = parser.parse_args()
    try:
        rows = query(args.file, args.source, args.target, args.role)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for s, x in rows:
        print(f"{s:.3f}  {x}")
    if not rows:
        print("No shared relation.")
