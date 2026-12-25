"""Separate addressing (QK) from expression (VO) in each first-layer head."""

import ctypes as c
import json
import numpy as np
import torch
from rank import inputs, tables, V, SIM
from common_scores import ROOT, Simulator
from hard_positions import (
    balanced,
    stream,
    lookup,
    fit,
    predict,
    states,
    final,
    subsets,
    behavior,
    paired,
)

# Each bit restores one head's component. Exact values retain grouped scores.
CASES = {
    "shipped": 0,
    "scores-0": 1,
    "scores-1": 2,
    "exact-scores": 3,
    "values-0": 4,
    "values-1": 8,
    "exact-values": 12,
    "head-0": 5,
    "head-1": 10,
    "both": 15,
}


def finish(ids, write):
    f = c.CDLL(str(ROOT / "build/bridge.so")).finish_write
    f.argtypes = [c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_void_p]
    ids = ids.int().contiguous()
    write = write.contiguous()
    b, n = ids.shape
    if (
        write.shape != (b, n, 128)
        or write.dtype != torch.double
        or write.device.type != "cpu"
    ):
        raise ValueError("Expected double CPU head writes")
    p = write.new_empty(b, n, V)
    if f(b, n, ids.data_ptr(), write.data_ptr(), p.data_ptr()):
        raise ValueError("Invalid prefix")
    return p.exp_()


def maps(m, ids, data, group, i):
    (s, ds), (v, dv) = data
    pairs = torch.zeros(V * V, dtype=torch.bool)
    pairs[group["pairs"]] = True
    values = torch.zeros(V, dtype=torch.bool)
    values[group["characters"]] = True
    n = ids.size(1)
    q, k = ids[:, :, None], ids[:, None, :]
    pair = []
    for exact in (False, True):
        score = s + ds * (pairs.view(V, V) | exact)
        a = score[2 * i + 1][q, k] + m.W[f"position.{i}"][:n, :n]
        a[:, :, 1:] += score[2 * i][q, k[:, :, :-1]]
        a = a.masked_fill(
            torch.ones(n, n, dtype=torch.bool).triu(1), -torch.inf
        ).softmax(-1)
        value = (v[i] + dv[i] * (values[:, None] | exact))[ids]
        pair.append((a, value))
    return pair


def recent_maps(m, ids, data, group, i):
    """Independent dense reconstruction of the C recent-quarter rule."""
    (s, ds), (v, dv) = data
    basis = torch.tensor(
        json.loads((SIM / "value_basis.json").read_text())[i], dtype=v.dtype
    )
    approx = v[i] + dv[i] @ basis.T @ basis
    n = ids.size(1)
    j = torch.arange(n)
    length = j[:, None] + 1
    lag = j[:, None] - j
    slots = (2 * length - 1) // 4
    q, k = ids[:, :, None], ids[:, None, :]
    l = 2 * i
    score = s[l + 1][q, k] + ds[l + 1][q, k] * (2 * lag < slots)
    prev = k[:, :, :-1]
    score[:, :, 1:] += s[l][q, prev] + ds[l][q, prev] * (2 * lag[:, 1:] + 1 < slots)
    score += m.W[f"position.{i}"][:n, :n]
    a = score.masked_fill(lag < 0, -torch.inf).softmax(-1)
    b, w = maps(m, ids, data, group, i)[1]
    local = lag < length // 4

    def retrieve(weights):
        return (weights * local) @ w + (weights * ~local) @ approx[ids]

    return a, b, [retrieve(a), retrieve(b), a @ w, b @ w]


def rel(x, y):
    return float((x - y).norm() / y.norm())


def head(m, ids, data, group, i, masks):
    a, b, writes = recent_maps(m, ids, data, group, i)
    report = {}
    for k, mask in masks.items():
        report[k] = dict(
            attention_tv=float((a - b).abs().sum(-1)[mask].mean() / 2),
            same_source=float((a.argmax(-1) == b.argmax(-1))[mask].double().mean()),
            write_error=rel(writes[0][mask], writes[3][mask]),
            score_error=rel(writes[2][mask], writes[3][mask]),
            value_error=rel(writes[1][mask], writes[3][mask]),
        )
    return writes, report


def review(m, ids, data, group, table):
    x, _, a = states(m, ids)
    ref = final(m, ids, x, a)
    groups = subsets(ref, lookup(table, ids)[0], final(m, ids, x, torch.zeros_like(a)))
    masks = {k: groups[k] for k in ("all", "miss", "both")}
    heads, details = zip(*(head(m, ids, data, group, i, masks) for i in range(2)))
    scores = {}
    stock = Simulator()(ids, 4)[2]
    for name, bits in CASES.items():
        write = sum(
            heads[i][((bits >> i) & 1) + 2 * ((bits >> (2 + i)) & 1)] for i in range(2)
        )
        p = finish(ids, write)
        if name == "shipped":
            torch.testing.assert_close(p, stock, atol=1e-10, rtol=0)
        row = behavior(p, ref, masks)
        row["gain"] = paired(p, stock, ref, masks["miss"])
        if name == "values-0":
            first = p
        if name == "values-1":
            row["vs_head0"] = paired(p, first, ref, masks["miss"])
        scores[name] = row
        print(name, row["miss"]["top"], flush=True)
    return dict(
        counts={k: int(v.sum()) for k, v in masks.items()}, heads=details, scores=scores
    )


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, group = inputs()
    data = tables(m, group)
    table = fit(train, predict(m, train))
    cache = ROOT.parent / "ex86/build/floor86000.npy"
    poems = torch.tensor(np.load(cache)) if cache.exists() else stream(m, 86000, 2)
    result = {}
    for key, ids in (("poems", poems), ("balanced", balanced(86002, 48))):
        result[key] = review(m, ids, data, group, table)
    output = ROOT / "head_recent.json"
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
