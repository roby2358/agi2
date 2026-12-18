"""Compare independent NumPy inference with PyTorch's low-rank layer and merge."""

import json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from replay import ROOT, load

sys.path.insert(0, str(ROOT.parents[1] / "semantic"))
from src.lora import Adapter, merge


def projection(head, rank):
    a, b = head.adapter
    out, width = head.O.shape
    layer = nn.Linear(width, out, bias=False, dtype=torch.float64)
    layer.weight.data.copy_(torch.from_numpy(head.O))
    model = nn.Module()
    model.w_o = Adapter(layer, rank, rank)
    model.w_o.a.weight.data.copy_(torch.from_numpy(a[:rank]))
    model.w_o.b.weight.data.copy_(torch.from_numpy(b[:, :rank]))
    return model


@torch.no_grad()
def verify():
    models = load()
    h = models["leadership"]
    ref = json.loads((ROOT / "reference.json").read_text())
    goal = np.array(ref["goal"])
    assert np.allclose(h.matrix(hard=True), ref["original"], atol=1e-12, rtol=0)
    expected = {
        "king": "wolf",
        "kingdom": "pack",
        "governor": "beta",
        "province": "group",
    }
    result = []
    for r in range(1, len(h.adapter[0]) + 1):
        model = projection(h, r)
        if r == 1:
            state = {n: p for n, p in model.state_dict().items() if ".base." not in n}
            torch.save(state, ROOT / "rank1.pt")
            restored = projection(h, r)
            restored.w_o.b.weight.zero_()
            restored.load_state_dict(
                torch.load(ROOT / "rank1.pt", weights_only=True), strict=False
            )
            model = restored
        for hard in (True, False):
            inputs = torch.from_numpy(h.values(hard))
            out = model.w_o(inputs)
            projected = h.w["readout"] @ out.numpy().T
            np.testing.assert_allclose(projected, h.matrix(r, hard), atol=1e-12)
        merged = merge(model)
        torch.testing.assert_close(merged.w_o(inputs), out, atol=1e-12, rtol=0)
        assert all(h.query(n, r) == v for n, v in expected.items())
        err = float(np.linalg.norm(h.matrix(r, True) - goal))
        result.append(dict(rank=r, error=err, parameters=r * sum(h.O.shape)))
    assert result[-1]["error"] < 1e-12
    assert h.query("king") == "alpha"
    assert models["kingdom-fleet"].query("king") == "admiral"
    for k in ("kingdom-pack", "pack-fleet", "kingdom-fleet"):
        model = models[k]
        assert all(model.query(n) is not None for n in model.src)
    tests = json.loads((ROOT.parent / "ex21/results.json").read_text())["tests"]
    for text, gold in tests:
        words = text.rstrip(".").split()
        raw = (
            words[0],
            {"commanded": "command", "seen": "see"}[words[-3]],
            words[-1],
            int("not" in words),
        )
        assert models["passive"].slots(raw) == tuple(gold)
    assert models["followup"].slots(("king", "pack", "fleet")) == (
        "king",
        "fleet",
        "pack",
    )
    print(h.O.shape, result)
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    verify()
