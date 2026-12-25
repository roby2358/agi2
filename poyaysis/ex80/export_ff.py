"""Export ex81 routing assignments and the ex83 matched RMS ratio."""

import json
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file


def export():
    groups = json.loads(Path("../ex81/results.json").read_text())["groups"]
    paths = [-1] * 128
    for i, name in enumerate(("induction", "semantics", "structure")):
        for unit in groups[name]:
            if paths[unit] != -1:
                raise ValueError("Duplicate assignment")
            paths[unit] = i
    if -1 in paths:
        raise ValueError("Incomplete partition")
    records = json.loads(Path("../ex83/results.json").read_text())["families"]["L1.58"][
        "units"
    ]
    w = load_file("../ex76/model.safetensors")["layers.1.second"].astype(float)
    rms = [records[str(u)]["strength"] / np.linalg.norm(w[:, u]) for u in (58, 123)]
    return {"paths": paths, "rms_58_over_123": float(rms[0] / rms[1])}


if __name__ == "__main__":
    Path("build").mkdir(exist_ok=True)
    Path("build/feedforward.json").write_text(json.dumps(export(), indent=2) + "\n")
