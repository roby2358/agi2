"""Compare the word-conditioned transition to re-encoding the latest 16."""

import json
import numpy as np
from .relay import fit, update, V, ROWS, ROOT, unit


def compare(name, depart):
    total = np.zeros(6)
    count = 0
    for row in ROWS:
        if len(row) <= 16:
            continue
        history = V[row]
        current = history[:16].mean(0)
        carried = current.copy()
        initial = current.copy()
        for t, y in enumerate(row[16:], 16):
            true = history[t - 15 : t + 1].mean(0)
            if name == "fixed":
                step = current
            else:
                step = update(current, y, name, depart)
                carried = update(carried, y, name, depart)
            total += [
                true @ true,
                np.sum((step - true) ** 2),
                np.sum((carried - true) ** 2),
                unit(carried) @ unit(true),
                unit(carried) @ unit(initial),
                np.linalg.norm(carried),
            ]
            count += 1
            current = true
    return dict(
        n=count,
        relative_step_rmse=np.sqrt(total[1] / total[0]),
        relative_recursive_rmse=np.sqrt(total[2] / total[0]),
        recent_cosine=total[3] / count,
        opening_cosine=total[4] / count,
        mean_norm=total[5] / count,
    )


if __name__ == "__main__":
    depart = fit()
    out = {k: compare(k, depart) for k in ("fixed", "fast", "medium", "slow", "fitted")}
    print(out)
    (ROOT / "diagnostic.json").write_text(json.dumps(out, indent=2) + "\n")

    previous = json.loads((ROOT.parent / "ex110k" / "paired.json").read_text())
    relay = json.loads((ROOT / "paired.json").read_text())
    stats = {}
    for name, trial in relay.items():
        a = np.array(trial["losses"])
        b = np.array(previous["fixed"]["losses"])
        np.testing.assert_array_equal(a[:, :2], b[:, :2])
        ix = np.random.default_rng(110).integers(len(a), size=(10000, len(a)))
        delta = (a[:, 2] - b[:, 2])[ix].sum(1) / a[ix, 1].sum(1)
        stats[name] = np.percentile(delta, [2.5, 97.5]).tolist()
    (ROOT / "loss_intervals.json").write_text(json.dumps(stats, indent=2) + "\n")
