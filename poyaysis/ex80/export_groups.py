"""Export the 16-group cuts and ex80's fixed correction budget for the C simulator."""

import json
from pathlib import Path

import numpy as np

from exceptions import Daughter, abstract, exact, frequency, order
from group_sweep import cuts


def main():
    data = json.loads(Path("group_sweep.json").read_text())
    model = Daughter.load("../ex76")
    assert list(model.vocab) == data["vocab"]
    truth = exact(model)
    counts = frequency(np.load("build/fit.npz")["ids"])
    result = {}
    for name, run in data["runs"].items():
        labels = next(x for x in cuts(run["tree"]) if x.max() == 15)
        base, _ = abstract(truth, labels)
        pairs, values = order(truth, base, counts)
        result[name] = {
            "labels": labels.tolist(),
            "pairs": pairs[:2048].tolist(),
            "characters": values[:32].tolist(),
        }
    Path("build/groups16.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
