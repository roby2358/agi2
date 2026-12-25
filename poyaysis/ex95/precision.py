"""How much fidelity does the exact-read selector need?"""

import ctypes as c
import json
from pathlib import Path
import numpy as np
import torch
from measure import priorities
from rank import inputs, tables, V
from review_sets import reviews
from hard_positions import paired, behavior
from study import run


def quantize(error, counts, bits):
    half = 2 ** (bits - 1)
    edges = torch.cat(
        (
            torch.linspace(0, 0.75, half + 1, dtype=torch.double)[1:],
            torch.linspace(0.75, 1, half + 1, dtype=torch.double)[1:-1],
        )
    )
    result = torch.empty_like(error, dtype=torch.uint8)
    for x, w, out in zip(
        error.reshape(2, -1), counts.reshape(2, -1), result.view(2, -1)
    ):
        order = x.argsort()
        cut = x[order[torch.searchsorted(w[order].cumsum(0), w.sum() * edges)]]
        out.copy_(torch.bucketize(x, cut))
    return result


def pack(x, bits):
    if not 1 <= bits <= 4 or x.min() < 0 or x.max() >= 2**bits:
        raise ValueError("Invalid priority code")
    digits = (x.numpy().reshape(-1, 1) >> np.arange(bits)) & 1
    return torch.from_numpy(np.packbits(digits, bitorder="little"))


def aggregate(rows, index, size):
    flat = index.flatten()
    sums = rows.new_zeros(len(rows), size).index_add_(1, flat, rows.flatten(1))
    return sums / torch.bincount(flat, minlength=size).clamp_min(1)


def programs(train, data, group):
    error, freq = priorities(train, data)
    visits = torch.arange(train.size(1), 0, -1, dtype=torch.double).expand_as(train)
    weights = torch.bincount(train.flatten(), weights=visits.flatten(), minlength=V)
    counts = (freq[0], weights.repeat(2, 1))
    result = {"full": (0, *error), "frequency": (0, *freq)}
    for bits in range(1, 5):
        result[f"bit{bits}"] = (
            bits,
            *(pack(quantize(e, w, bits), bits) for e, w in zip(error, counts)),
        )
    labels = torch.tensor(group["labels"])
    pair = 2 * (16 * labels[:, None] + labels[None, :]) + torch.eye(V, dtype=torch.long)

    def grouped(s, v):
        return -1, aggregate(s, pair, 512), aggregate(v, labels, 16)

    result["groupError"] = grouped(*error)
    result["magnitude"] = grouped(data[0][0].abs(), data[1][0].square().sum(-1))
    result["constant"] = (
        -1,
        torch.zeros(4, 512, dtype=torch.double),
        torch.zeros(2, 16, dtype=torch.double),
    )
    return result


def ranked(ids, program, recent):
    bits, s, v = program
    b, n = ids.shape
    ids = ids.int().contiguous()
    for x, size in zip((s, v), ((4 * 512, 32) if bits == -1 else (4 * V * V, 2 * V))):
        expected = size if bits <= 0 else size * bits // 8
        if (
            x.numel() != expected
            or x.dtype != (torch.double if bits <= 0 else torch.uint8)
            or not x.is_contiguous()
            or x.is_cuda
            or ids.is_cuda
        ):
            raise ValueError("Invalid priority map")
    counts = torch.zeros(n, 3, dtype=torch.double)
    writes = torch.empty(b, n, 128, dtype=torch.double)
    logp = torch.empty(b, n, V, dtype=torch.double)
    f = c.CDLL("build/partial.so").ranked
    f.argtypes = [c.c_int] * 2 + [c.c_void_p] * 3 + [c.c_int] * 2 + [c.c_void_p] * 3
    if f(
        b,
        n,
        ids.data_ptr(),
        s.data_ptr(),
        v.data_ptr(),
        bits,
        recent,
        counts.data_ptr(),
        writes.data_ptr(),
        logp.data_ptr(),
    ):
        raise ValueError("Invalid inputs")
    widths = torch.arange(1, n + 1)
    for i, x in enumerate((2 * widths - 1, widths)):
        if not torch.equal(counts[:, i], 2 * b * (x // 4)):
            raise AssertionError("Incorrect read count")
    return logp.exp_(), writes, float(counts[:, 2].sum() / (2 * b * n))


def review(ids, ref, masks, maps):
    stock = run(ids, torch.zeros(V, dtype=torch.uint8))[0]
    rows = {"shipped": behavior(stock, ref, masks)}
    for name, program in maps.items():
        for recent in (False, True):
            key = name + ("-late" if recent else "")
            p, _, mass = ranked(ids, program, recent)
            if key == "full":
                full = p
            if not recent:
                early = p
            row = behavior(p, ref, masks)
            row.update(
                mass=mass,
                vs_full=paired(p, full, ref, masks["miss"]),
                vs_shipped=paired(p, stock, ref, masks["miss"]),
            )
            if recent:
                row["vs_early"] = paired(p, early, ref, masks["miss"])
            print(key, round(row["miss"]["top"] * 100, 2), flush=True)
            rows[key] = row
    return dict(counts={k: int(x.sum()) for k, x in masks.items()}, scores=rows)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, group = inputs()
    maps = programs(train, tables(m, group), group)
    out = {"bytes": {k: s.nbytes + v.nbytes for k, (_, s, v) in maps.items()}}
    for name, ids, ref, masks in reviews(m, train, 95000):
        print(name, flush=True)
        out[name] = review(ids, ref, masks, maps)
        Path("build/partial.json").write_text(json.dumps(out))
    Path("results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
