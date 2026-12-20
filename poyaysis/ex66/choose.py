"""Freeze two head orderings before scoring any test stories."""

import json
import time

from candidates import HERE, np
from prepare import CACHE
from select_heads import WIDTHS, greedy, refit


def choose():
    d = np.load(CACHE / "stats.npz")
    train = d["fit_g"], d["fit_b"]
    val = d["val_g"], d["val_b"]
    start = time.monotonic()
    incremental, gains = greedy(train, val, max(WIDTHS))
    report = {
        "pool_indices": d["keep"].tolist(),
        "incremental": incremental,
        "structural": list(range(max(WIDTHS))),
        "gains": gains,
        "seconds": time.monotonic() - start,
    }
    for name in ("structural", "incremental"):
        report[name + "_loss"] = [
            refit(train, val, report[name][:n])[1] for n in WIDTHS
        ]
    report["token_loss"] = refit(train, val, [])[1]
    (HERE / "choices.json").write_text(json.dumps(report) + "\n")
    print(
        report["seconds"],
        report["structural_loss"],
        report["incremental_loss"],
        flush=True,
    )


if __name__ == "__main__":
    choose()
