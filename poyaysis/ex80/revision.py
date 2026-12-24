"""Replay the head-role follow-up on the same held-out prefixes in every arm."""

from pathlib import Path
import json, subprocess
import numpy as np
from evaluate import ensemble, read, quality
from refine import trace, metrics
from specialize import FIXED, ADAPTIVE


def usage(ids):
    counts = subprocess.run(
        ["build/traces", *map(str, ADAPTIVE), "2"],
        input=ids.astype("<u2").tobytes(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        check=True,
    )
    return (np.fromstring(counts.stderr.decode(), sep=" ") / ids.size).tolist()


def replay():
    datasets = [np.load(f"build/{s}.npz") for s in ("fresh", "shuffled")]
    ids = np.concatenate([d["ids"] for d in datasets])
    ref = np.concatenate([d["ref"] for d in datasets]).reshape(-1, 384)
    split = datasets[0]["ids"].size
    out = {}
    for name, setting in [
        ("ex79", [1, 1, 1]),
        ("local_only", [256, 1, 1, 5]),
        ("both", [256, 1, 1, 15]),
        ("broad_only", FIXED),
        ("conditional", ADAPTIVE),
    ]:
        out[name] = trace(ids, setting)[2]
    for name in ("hard", "vote", "mixed", "adaptive", "channels"):
        cfg = read(name)
        d = trace(ids, cfg["setting"]) + (None,)
        out[name] = ensemble(name, d)
        if name == "channels":
            np.testing.assert_array_equal(d[2], out["conditional"])
        print(name, metrics(out[name][:split], ref[:split]), flush=True)
    result = {}
    for name, index in [
        ("poetry", slice(None, split)),
        ("shuffled", slice(split, None)),
    ]:
        q = ref[index]
        row = {"voting_fraction": usage(ids.ravel()[index].reshape(-1, 64))}
        for key, p in out.items():
            pred = p[index]
            np.testing.assert_allclose(pred.sum(1), 1, atol=1e-6, rtol=0)
            baseline = (
                "both"
                if key in ("ex79", "local_only", "broad_only", "conditional", "both")
                else "vote"
            )
            base = (out[baseline][index].argmax(1) == q.argmax(1)).astype(int)
            row[key] = dict(relative_to=baseline, **quality(pred, q, base))
        result[name] = row
    Path("revision.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    replay()
