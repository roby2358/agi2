"""Compile the endpoint selector inferred from donor answer positions."""

import json
import sys
from pathlib import Path

import numpy as np

from language_trial import extract, training

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ex14"))
from compiler import compile_maps


def build():
    samples = []
    for line in (training / "primer.txt").read_text().splitlines():
        text, _, rest = line.partition("?")
        parsed = extract(text)
        if parsed:
            k, edges, q = parsed
            samples.append((k, edges, q, rest.strip().lower().split()[1]))
    # Only use donor half. Permuting the edges supplies both address orders.
    associations = set()
    for k, edges, q, gold in samples[: len(samples) // 2]:
        if k != "bag":
            continue
        for pairs in [edges, edges[::-1]]:
            source = [a for a, v, b in pairs].index(q[1])
            dest = [b for a, v, b in pairs].index(gold)
            associations.add((source, dest))
    assert len(associations) == 2
    # Compile identity OV, one vector channel per distinct candidate within an episode.
    # Query rows select a physical key. Logical source index is mapped by the learned association.
    model = compile_maps([np.eye(2)], [], np.eye(2), np.eye(2), width=2, addresses=2)
    model.w["queries"] = model.w["queries"][[dict(associations)[i] for i in range(2)]]
    np.savez("results/bags.npz", **model.w)
    checks = []
    for k, edges, q, gold in samples[len(samples) // 2 :]:
        if k == "bag":
            checks.append(([edges[0][::2], edges[1][::2]], q[1], gold))
    Path("results/bags.json").write_text(
        json.dumps(
            dict(manifest=model.info, associations=sorted(associations), checks=checks)
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
