"""Measure order effects and audit the paired proposal controls."""

import gzip
import json
from collections import Counter
from run71 import ARMS, SEEDS, HERE, CACHE, np
from engine import TOK
from report import diagnostics, score, interval


def audit(logs, seed):
    recurring = logs[f"recurring_{seed}"]["trace"]
    matched = logs[f"matched_{seed}"]["trace"]
    random = logs[f"random_{seed}"]["trace"]
    gaps = []
    keys = Counter()
    targets = Counter()
    sequences = Counter()
    quarters = Counter()
    for a, b, c in zip(recurring, matched, random, strict=True):
        assert a["proposals"] == c["proposals"]
        assert len(set(map(tuple, a["sources"] + b["sources"]))) == 4
        for i, (e, f) in enumerate(zip(a["chosen"], a["matched"], strict=True)):
            assert (
                e["quarter"] == f["quarter"] == a["sources"][i][1] == b["sources"][i][1]
            )
            assert e["key"] != f["key"] and e["support"] >= 3
            gaps.append(abs(e["support"] - f["support"]))
            keys[TOK.decode(e["key"])] += 1
            targets[TOK.decode([e["answer"]])] += 1
            quarters[e["quarter"]] += 1
            sequences[TOK.decode(e["key"] + [e["answer"]])] += 1
    return {
        "sequences": sequences.most_common(),
        "gaps": dict(Counter(gaps)),
        "keys": keys.most_common(),
        "answers": targets.most_common(),
        "quarters": dict(quarters),
    }


def summarize():
    values = {}
    logs = {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f"{arm}_{seed}"
            values[name] = np.load(CACHE / f"{name}.npy")
            logs[name] = json.loads((CACHE / f"{name}.json").read_text())
    draws = np.random.default_rng(71).integers(500, size=(2000, 500))
    runs = {}
    for name, a in values.items():
        assert a.shape == (500, 8)
        np.testing.assert_array_equal(a[:, [3, 7]], values["token_710"][:, [3, 7]])
        arm, seed = name.rsplit("_", 1)
        row = {
            "all": score(a[:, :4]),
            "opening": score(a[:, 4:]),
            "later": score(a[:, :4] - a[:, 4:]),
            "search": diagnostics(logs[name]),
        }
        if arm == "recurring":
            row["audit"] = audit(logs, seed)
            row["minus"] = {
                k: interval(a, values[f"{k}_{seed}"], draws) for k in ARMS if k != arm
            }
            print(
                seed,
                row["audit"]["gaps"],
                row["audit"]["keys"][:4],
                row["audit"]["quarters"],
                row["search"]["widths"],
            )
            print({k: np.round(v[0], 6).tolist() for k, v in row["minus"].items()})
        if arm == "uniform_random":
            for u, r in zip(
                logs[f"uniform_{seed}"]["trace"], logs[name]["trace"], strict=True
            ):
                assert u["proposals"] == r["proposals"]
            row["minus"] = {
                k: interval(a, values[f"{k}_{seed}"], draws)
                for k in ("uniform", "random")
            }
        runs[name] = row
    (HERE / "results.json").write_text(json.dumps(runs, indent=2) + "\n")
    np.savez_compressed(HERE / "paired.npz", **values)
    (HERE / "traces.json.gz").write_bytes(
        gzip.compress(json.dumps(logs).encode(), mtime=0)
    )
    with np.load(CACHE / "recurring_710.npz") as f:
        np.savez_compressed(HERE / "model.npz", **f)
    for arm in ARMS:
        group = [runs[f"{arm}_{s}"] for s in SEEDS]
        print(
            arm,
            *[
                round(float(np.mean([m[k][v] for m in group])), 7)
                for k, v in [
                    ("all", "loss"),
                    ("all", "top1"),
                    ("all", "top5"),
                    ("opening", "loss"),
                    ("later", "loss"),
                    ("search", "online_loss"),
                ]
            ],
        )


if __name__ == "__main__":
    summarize()
