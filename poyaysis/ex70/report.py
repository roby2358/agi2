"""Per-order story bootstrap, search diagnostics and frozen demo model."""

import json
import gzip
from online import CACHE, ARMS, SEEDS, HERE, np


def score(a):
    t = a.sum(axis=0)
    return {
        "loss": t[0] / t[3],
        "top1": t[1] / t[3],
        "top5": t[2] / t[3],
        "positions": int(t[3]),
    }


def interval(a, b, draws):
    totals = (a - b)[draws].sum(axis=1)
    delta = totals[:, :3] / a[:, 3][draws].sum(axis=1)[:, None]
    return np.quantile(delta, [0.025, 0.975], axis=0).T.tolist()


def diagnostics(data):
    trace = data["trace"]
    accepted = [r for r in trace if r["selected"] < r["initial"]]
    final = trace[-1]["bank"]
    checkpoints = {}
    for i in (3, 23, 48):
        row = trace[i - 1]
        span = trace[:i]
        checkpoints[200 + i * 100] = {
            "cpu": row["cpu"],
            "wall": row["wall"],
            "rss_mib": row["rss"],
            "max_trial_features": max(r["feature_bytes"] for r in span),
            "windows": sum(r["windows"] for r in span if "windows" in r),
            "extracted": sum(len(r["proposals"]) for r in span),
            "geometric_window_head_pairs": sum(
                current["windows"] * len(previous["bank"])
                for previous, current in zip(span, span[1:])
                if "signals" in current and current["signals"][0][1] is not None
            ),
            "trial_fits": sum(r["trials"] for r in span),
        }
    proposals = [p for r in trace for p in r["proposals"]]
    return {
        "accepted": len(accepted),
        "replacements": len(accepted) - len(final),
        "widths": [sum(h[1] == i for h in final) for i in range(1, 6)],
        "ages": [48 - h[0] for h in final],
        "first_quarter": sum(p[-1] == 0 for p in proposals),
        "distinct_sources": len({tuple(p[2:4]) for p in proposals}),
        "no_spread": sum(
            s[2] == s[3] for r in trace if "signals" in r for s in r["signals"]
        ),
        "validation_gain": sum(r["initial"] - r["selected"] for r in trace) / 48,
        "online_loss": sum(r["positions"] * r["scan"] for r in trace)
        / sum(r["positions"] for r in trace),
        "drop_loss": data["removal"],
        "checkpoints": checkpoints,
    }


def report():
    values = {}
    logs = {}
    runs = {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}_{seed}"
            values[name] = np.load(CACHE / f"{name}.npy")
            logs[name] = json.loads((CACHE / f"{name}.json").read_text())
    draws = np.random.default_rng(70).integers(500, size=(2000, 500))
    for name, a in values.items():
        assert a.shape == (500, 8)
        np.testing.assert_array_equal(a[:, [3, 7]], values["token_700"][:, [3, 7]])
        arm, seed = name.split("_")
        runs[name] = {
            "all": score(a[:, :4]),
            "opening": score(a[:, 4:]),
            "later": score(a[:, :4] - a[:, 4:]),
            "search": diagnostics(logs[name]),
        }
        if arm == "predictive":
            runs[name]["minus"] = {
                k: interval(a, values[f"{k}_{seed}"], draws) for k in ARMS if k != arm
            }
            for p, r in zip(logs[name]["trace"], logs[f"random_{seed}"]["trace"]):
                assert p["proposals"] == r["proposals"]
        print(name, runs[name]["all"], runs[name]["search"]["widths"])
    (HERE / "results.json").write_text(json.dumps(runs, indent=2) + "\n")
    np.savez_compressed(HERE / "paired.npz", **values)
    (HERE / "traces.json.gz").write_bytes(
        gzip.compress(json.dumps(logs).encode(), mtime=0)
    )
    with np.load(CACHE / "predictive_700.npz") as f:
        np.savez_compressed(HERE / "model.npz", **f)


if __name__ == "__main__":
    report()
