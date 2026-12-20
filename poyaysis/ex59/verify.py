"""Check a saved ex59 run against original passage operators."""

import json
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
from model import HERE, forward, generate, load, select_build


def check(out, n, rows):
    ET.parse(out / "rank.svg")
    data = json.loads((out / "results.json").read_text())
    reg = json.loads((out / "registry.json").read_text())
    ids = reg["source_rows"]
    assert len(set(ids)) == len(ids) == n
    meta = reg["candidates"]
    assert len(meta) == n * 8
    assert sorted(i for g in reg["clusters"] for i in g["members"]) == list(
        range(n * 8)
    )
    tok, x, u, w = load(out)
    chosen = data["thresholds"]["0.9"]["reps"]
    assert len(set(chosen)) == 12
    fs = []
    for h, i in enumerate(chosen):
        m = meta[i]
        start = m["offset"]
        s = tok.encode(rows[ids[m["story"]]]["story"]).ids[start : start + 16]
        z = x[s]
        f = u[:, h] @ u[:, h].T
        fs.append(f.ravel() / np.linalg.norm(f))
        ts = np.stack([z[j:].T @ z[:-j] for j in range(1, m["lags"] + 1)])
        assert np.isclose(
            np.linalg.norm(f @ ts - ts @ f) / np.linalg.norm(ts), m["error"]
        )
        assert np.allclose(f @ f, f)
        a = np.exp(z[-1] @ f @ z.T / np.sqrt(u.shape[-1]))
        assert np.allclose(
            forward(x, u, s).reshape(16, 12, 64)[-1, h], a @ z @ f / a.sum()
        )
    assert np.triu(np.array(fs) @ np.array(fs).T, 1).max() < 0.9
    prompts = ["Once upon a time", "The little girl", "One day, a dog"]
    assert [generate(tok, x, u, w, p, penalty=1) for p in prompts] == data["generation"]
    print(n, "stories verified", Counter(m["rank"] for m in meta))
    return ids


if __name__ == "__main__":
    n, out = select_build()
    rows = json.loads((HERE.parents[1] / "samples/data00.json").read_bytes())
    check(out, n, rows)
