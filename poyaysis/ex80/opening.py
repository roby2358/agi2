"""Does the FFN0 opening-associated unit 33 support the pointer's k3 peak?"""

import json
from pathlib import Path

import numpy as np

from prediction_slots import Daughter, clauses, slot_rows, torch


def intervention(model, layer, units, keep_only):
    weights = model.W.copy()
    key = f"layers.{layer}.second"
    matrix = weights[key].clone()
    if keep_only:
        matrix.zero_()
        matrix[:, units] = weights[key][:, units]
    else:
        matrix[:, units] = 0
    weights[key] = matrix
    return Daughter(weights, {"config": model.c, "vocab": model.vocab})


def measure(model, ids, starts):
    batches = []
    for i in range(0, len(ids), 100):
        slots, _, _ = slot_rows(model, ids[i:i+100], starts[i:i+100])
        batches.append(slots[:, -1, 2, :])
    raw = np.concatenate(batches)
    log_peak = np.log(raw[:, 2]) - np.log(raw[:, [1, 3]]).mean(1)
    return raw, log_peak


def interval(values):
    mean = values.mean()
    margin = 1.96 * values.std(ddof=1) / np.sqrt(len(values))
    return [float(x) for x in (mean, mean - margin, mean + margin)]


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model = Daughter.load("../ex76")
    ids, starts = clauses(model, 2000)
    arms = {
        "intact": model,
        "no33": intervention(model, 0, [33], False),
        "control4": intervention(model, 0, [4], False),
        "no85": intervention(model, 0, [85], False),
        "no78": intervention(model, 1, [78], False),
        "noFF0": intervention(model, 0, [], True),
        "only33": intervention(model, 0, [33], True),
        "noFF1": intervention(model, 1, [], True),
    }
    peaks, leads, results = {}, {}, {}
    for name, arm in arms.items():
        slots, peaks[name] = measure(arm, ids, starts)
        leads[name] = 100 * (slots[:, 2] - slots[:, 4])
        results[name] = {
            "k3_minus_k5_pp": interval(leads[name]),
            "lead_change_pp": interval(leads[name] - leads["intact"]),
            "slot_percent": (100 * slots.mean(0)).tolist(),
            "log_peak": interval(peaks[name]),
            "paired_change": interval(peaks[name] - peaks["intact"]),
        }
        print(name, np.round(results[name]["slot_percent"], 4),
              np.round(results[name]["k3_minus_k5_pp"], 5), flush=True)
    contrasts = {f"{a}-{b}": interval(peaks[a] - peaks[b])
                 for a, b in [("no33", "control4"), ("no33", "no85"), ("only33", "noFF0")]}
    contrasts["only33-noFF0_lead_pp"] = interval(leads["only33"] - leads["noFF0"])
    print(contrasts)
    Path("opening.json").write_text(json.dumps(
        {"n": len(ids), "arms": results, "contrasts": contrasts}, indent=2) + "\n")


if __name__ == "__main__":
    main()
