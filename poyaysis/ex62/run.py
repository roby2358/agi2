"""Select before testing. Save scores, head provenance and paired intervals."""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false"
)
import json
import resource
import time
from pathlib import Path

import numpy as np
from study import compare, data, discover, evaluate, fit, heads, moments, scores, select

HERE = Path(__file__).resolve().parent


def examples(tok, stories, a, b):
    truth = np.concatenate([s[1:] for s in stories])
    ends = np.cumsum([len(s) - 1 for s in stories])
    result = {}
    for label, mask in [
        ("gain", (a != truth) & (b == truth)),
        ("loss", (a == truth) & (b != truth)),
    ]:
        result[label] = {"count": int(mask.sum()), "examples": []}
        for i in np.flatnonzero(mask)[:3]:
            j = np.searchsorted(ends, i, side="right")
            n = int(i - (ends[j - 1] if j else 0) + 1)
            result[label]["examples"].append(
                [
                    tok.decode(stories[j][max(0, n - 16) : n].tolist()),
                    *[tok.decode([int(v[i])]) for v in (a, b, truth)],
                ]
            )
    return result


def run():
    start = time.monotonic()
    tok, x, parts, ids = data()
    streams = [[x[i] for i in s] for s in parts[:3]]
    row, _, pool, u = discover(streams[0])
    print("pool", len(pool), flush=True)
    h = streams[0][0]
    assert np.allclose(heads(h, u)[:24], heads(h[:24], u))
    train, val = [moments(streams[i], parts[i], len(x), u) for i in (1, 2)]
    methods = ["structural", "standalone", "incremental"] + [
        f"random{i}" for i in range(620, 625)
    ]
    choices = select(pool, u, train, val, methods)
    for name, r in list(choices.items()):
        assert len(r["ids"]) == 12
        n = r["positive_prefix"]
        if n < 12:
            choices[name + "_short"] = {"ids": r["ids"][:n]}
    choices["empty"] = {"ids": []}
    print("selected", time.monotonic() - start, flush=True)
    test = [x[i] for i in parts[3]]
    stats = {}
    preds = {}
    weights = {"u": u}
    for name, r in choices.items():
        pick = r["ids"]
        weights[name] = fit(train, pick)
        st, pred = evaluate(test, parts[3], weights[name], u[:, pick])
        r["test"] = scores(st)
        stats[name] = st
        preds[name] = pred
        print(name, r["test"], flush=True)
    intervals = {
        a + "-" + b: compare(stats[a], stats[b])
        for a, b in [("incremental", "standalone"), ("standalone", "structural")]
        + [(s, "structural") for s in stats if s not in ("structural", "standalone")]
    }
    np.savez_compressed(HERE / "heads.npz", **weights)
    result = {
        "discovery": row,
        "pool": pool,
        "choices": choices,
        "intervals": intervals,
        "changes": examples(tok, parts[3], preds["structural"], preds["incremental"]),
        "seconds": time.monotonic() - start,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "splits.json").write_text(json.dumps(ids) + "\n")


if __name__ == "__main__":
    run()
