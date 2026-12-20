"""Check saved ex60 models and traces without the training corpus."""

import json

import numpy as np
from block import BASE, HERE, PROMPTS, attention, generate, load, nonlinear, trace


def verify():
    model = load()
    tok, x, u, params, read = model
    data = json.loads((HERE / "results.json").read_text())
    baseline = json.loads((BASE / "results.json").read_text())
    assert data["generations"]["A"] == baseline["generation"]
    for name in read:
        assert [generate(model, name, p, penalty=1) for p in PROMPTS] == data[
            "generations"
        ][name]
    ids = tok.encode(" ".join(PROMPTS * 4)).ids
    a, h, _ = attention(x, u, ids)
    assert np.allclose(attention(x, u, ids[:18])[1], h[:18])
    assert np.allclose(attention(x, u, ids[-16:])[0][-1], a[-1])
    for par in params.values():
        w, b, k = par
        assert (w.shape, b.shape, k) == ((64, 256), (256,), 128)
        v = w[:, :k]
        assert np.allclose(v, -w[:, 128:])
        assert np.allclose(np.linalg.norm(v, axis=0), 1)
        z = h @ v
        expected = (np.sign(z) * np.maximum(abs(z) + b[:k], 0)) @ v.T / k
        assert np.allclose(nonlinear(h, par)[2], expected)
    t = trace(model, PROMPTS[2])
    assert t["next_id"] == data["trace"]["next_id"]
    assert np.isclose(t["score"], data["trace"]["score"])
    for unit in t["units"]:
        assert data["discovery"]["sources"][unit["direction"]]["text"]
    m = data["evaluation"]
    p = m["D_vs_B"]
    assert p["gained"] - p["lost"] == m["correct"]["D"][0] - m["correct"]["B"][0]
    print("Verified six readouts, four FFNs, causal window, trace and 18 generations.")


if __name__ == "__main__":
    verify()
