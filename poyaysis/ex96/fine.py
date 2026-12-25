"""Exploratory eighth-step calibration around the central cell."""

import json
from pathlib import Path
from itertools import product
import torch
from experiment import inputs, calibrate, windows, reviews, paired, behavior, EQUAL, key


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, _ = inputs()
    tv, chosen, _ = calibrate(m, train[:96], list(product((3, 4, 5), repeat=2)))
    result = dict(tv={key(k): v for k, v in tv.items()}, chosen=key(chosen))
    Path("build/fine_selection.json").write_text(json.dumps(result))
    print("chosen", key(chosen), flush=True)
    for name, ids, ref, masks in reviews(m, train, 96000):
        equal = windows(ids, EQUAL)[0]
        p, _, stats = windows(ids, chosen)
        result[name] = dict(
            **behavior(p, ref, masks),
            **stats,
            vs_equal={k: paired(p, equal, ref, z) for k, z in masks.items()},
        )
    Path("fine.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
