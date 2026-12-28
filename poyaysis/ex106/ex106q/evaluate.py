"""Use the same word predictions for ordinary and counterfactual tests."""

import json
import sys
from collections import defaultdict
import numpy as np
from ensemble import ROOT, ARTIFACT, compile_model, predictions
from head_trials import load, rank_metrics
from studies import load_bank
from suite import swap


def collect(model, x, y):
    parts = defaultdict(list)
    for i in range(0, len(x), 256):
        sl = slice(i, i + 256)
        for mode, p in predictions(model, x[sl], True):
            raw = np.log(p.clip(1e-300))
            parts[mode].append(rank_metrics(raw, y[sl], model["terms"]))
    return {
        k: {
            metric: np.concatenate([row[metric] for row in batches])
            for metric in batches[0]
        }
        for k, batches in parts.items()
    }


def report(values):
    out = {}
    for mode, v in values.items():
        d = v - values["aligned4"]
        out[mode] = dict(
            mean=float(v.mean()),
            delta=float(d.mean()),
            se=float(d.std(ddof=1) / np.sqrt(len(d))),
        )
    return out


def prediction_test(model, rows, content):
    x, y = rows[:, :24], rows[:, 24]
    stats = collect(model, x, y)
    repeat = (x == y[:, None]).any(1)
    result = {}
    for group, mask in dict(
        all=y > 0, repeated=repeat, new_content=content[y] & ~repeat, content=content[y]
    ).items():
        result[group] = dict(n=int(mask.sum()))
        for metric in stats["aligned4"]:
            result[group][metric] = report(
                {k: v[metric][mask] for k, v in stats.items()}
            )
    return result


def margins(model, x, yes, no):
    out = defaultdict(list)
    wins = defaultdict(list)
    for i in range(0, len(x), 256):
        s = slice(i, i + 256)
        for k, p in predictions(model, x[s], True):
            index = np.arange(len(p))
            wins[k].append(p.argmax(1) == yes[s])
            out[k].append(np.log(p[index, yes[s]]) - np.log(p[index, no[s]]))
    return {k: np.concatenate(v) for k, v in out.items()}, report(
        {k: np.concatenate(v).astype(float) for k, v in wins.items()}
    )


def fixtures(size, count):
    rng = np.random.default_rng(10617)
    # One 24-word prefix per exchange/order. The end is common across all
    # cases of a fixture. Querying a after one filler tests delayed recall.
    rows = []
    for _ in range(count):
        ids = rng.choice(np.arange(1, size), 24, replace=False)
        a, b, x, y, u, v = ids[:6]
        for first, second, right, other in ((x, y, u, v), (y, x, v, u)):
            for pairs in ([a, first, b, second], [b, second, a, first]):
                prefix = [x, u, y, v, *pairs, *ids[6:20], a, ids[20]]
                rows.append([*prefix, first, second, right, other])
    return np.array(rows)


def binding(model):
    rows = fixtures(len(model["terms"]), 256)
    x = rows[:, :24]
    out = {}
    for key, prompt in (("immediate", x[:, :-1]), ("delayed", x)):
        # Same prefix for both tasks. Compare separate preference pairs.
        for task, col in (("lookup", 24), ("consequence", 26)):
            d, top1 = margins(model, prompt, rows[:, col], rows[:, col + 1])
            out[key + "_" + task] = dict(
                top1=top1,
                preference=report(
                    {
                        k: ((v > 1e-10) + 0.5 * (np.abs(v) <= 1e-10))
                        .reshape(-1, 4)
                        .mean(1)
                        for k, v in d.items()
                    }
                ),
                complete=report(
                    {
                        k: (v.reshape(-1, 4) > 1e-10).all(1).astype(float)
                        for k, v in d.items()
                    }
                ),
            )
    return out


def names(model):
    b = load_bank()
    probes = []
    for x, y, z in swap(b["x"], b["y"][:, 0], b["terms"]):
        i = np.flatnonzero(y != z)[0]
        probes.append([*np.concatenate([x, y[:i]])[-24:], y[i], z[i]])
    rows = np.array(probes)
    d, _ = margins(model, rows[:, :24], rows[:, 24], rows[:, 25])
    return dict(
        n=len(rows) // 2,
        preference=report(
            {
                k: ((v > 1e-10) + 0.5 * (np.abs(v) <= 1e-10)).reshape(-1, 2).mean(1)
                for k, v in d.items()
            }
        ),
        both=report(
            {k: (v.reshape(-1, 2) > 1e-10).all(1).astype(float) for k, v in d.items()}
        ),
    )


def main():
    bank, held = load()
    if "--reuse" not in sys.argv:
        compile_model(bank)
    with np.load(ARTIFACT) as f:
        model = dict(f)
    np.testing.assert_array_equal(model["terms"], bank["terms"])
    eligible = held[held[:, 24] != 0]
    assert len(eligible) >= 8000
    result = {}
    for key, rows in (("first", eligible[:4000]), ("last", eligible[-4000:])):
        r = prediction_test(model, rows, bank["content"])
        result[key] = r
        for mode in r["all"]["bits"]:
            print(
                key,
                mode,
                *[
                    round(r[g][m][mode]["mean"], 5)
                    for g, m in (
                        ("all", "bits"),
                        ("all", "top1"),
                        ("all", "top32"),
                        ("new_content", "top32"),
                    )
                ],
                flush=True,
            )
    result["names"] = names(model)
    result["binding"] = binding(model)
    (ROOT / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
