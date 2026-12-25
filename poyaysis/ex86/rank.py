"""Attribute two losses to shared exception gates without changing Daughter."""

import json
import os
from pathlib import Path
import numpy as np
import torch
from exceptions import exact, abstract, V
from intertwine84 import Daughter, attention, final, rms_norm

SIM = Path(os.environ["DAUGHTER_SIM"])
BUDGET = (2048, 32)


def inputs():
    m = Daughter.load("../ex76")
    ids = torch.tensor(np.loadtxt(SIM / "calibration.txt", dtype=np.int64))
    group = json.loads((SIM / "groups.json").read_text())["frequency"]
    return m, ids, group


def tables(m, group):
    truth = exact(m)
    base, _ = abstract(truth, np.asarray(group["labels"]))
    return [(torch.tensor(b), torch.tensor(t - b)) for b, t in zip(base, truth)]


def write(m, ids, data, gates):
    (s, ds), (v, dv) = data
    scores = s + ds * gates[0]
    values = v + dv * gates[1][:, None]
    n = ids.shape[1]
    q, k = ids[:, :, None], ids[:, None, :]
    mask = torch.ones(n, n, dtype=torch.bool).triu(1)
    out = 0
    for i in range(2):
        a = scores[2 * i + 1][q, k] + m.W[f"position.{i}"][:n, :n]
        a[:, :, 1:] += scores[2 * i][q, k[:, :, :-1]]
        out = out + a.masked_fill(mask, -torch.inf).softmax(-1) @ values[i][ids]
    return out


def downstream(m, ids, a):
    x = m.embed[ids] + a
    x = x + (rms_norm(x) @ m.W["layers.0.first"].T).relu() @ m.W["layers.0.second"].T
    return final(m, ids, x, attention(m, x, 1))


def gates(t):
    return [
        torch.full(shape, float(t), dtype=torch.double, requires_grad=True)
        for shape in ((V, V), (V,))
    ]


def importance(m, train, data):
    totals = {
        k: [torch.zeros_like(g) for g in gates(0)] for k in ("local", "downstream")
    }
    for ids in train.split(32):
        ref = attention(m, m.embed[ids], 0)
        target = downstream(m, ids, ref)
        for t in (0.25, 0.75):
            g = gates(t)
            a = write(m, ids, data, g)
            local = (a - ref).square().sum()
            p = downstream(m, ids, a)
            kl = (target * (target.log() - p.log())).sum()
            for key, loss in (("local", local), ("downstream", kl)):
                grads = torch.autograd.grad(loss, g, retain_graph=key == "local")
                for total, grad in zip(totals[key], grads):
                    total.sub_(grad / 2)
    return totals


def choose(scores):
    assert all(torch.isfinite(v).all() for v in scores)
    return [
        v.flatten().argsort(descending=True, stable=True)[:k].tolist()
        for v, k in zip(scores, BUDGET)
    ]


def main():
    torch.set_num_threads(2)
    m, train, group = inputs()
    data = tables(m, group)
    masks = {"shipped": [group["pairs"], group["characters"]]}
    for name, scores in importance(m, train, data).items():
        masks[name] = choose(scores)
        print(
            name, [len(set(a) & set(b)) for a, b in zip(masks[name], masks["shipped"])]
        )
    Path("masks.json").write_text(json.dumps(masks) + "\n")


if __name__ == "__main__":
    main()
