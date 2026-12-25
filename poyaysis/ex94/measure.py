"""Compare alternative uses of a fixed per-query allowance of exact reads."""

import ctypes as c
import json
from pathlib import Path
import torch
import numpy as np
from exceptions import frequency
from hard_positions import behavior, paired
from rank import SIM, V, inputs, tables
from review_sets import reviews
from study import policies, run


def priorities(train, data):
    (_, ds), (_, dv) = data
    basis = torch.tensor(
        json.loads((SIM / "value_basis.json").read_text()), dtype=torch.double
    )
    error = (ds.abs(), (dv - (dv @ basis.mT) @ basis).square().sum(-1))
    pair, token = frequency(train.numpy())
    freq = (torch.tensor(pair).double(), torch.tensor(token).double().repeat(2, 1))
    return error, freq


def upper_quartile(error, counts):
    flags = torch.empty_like(error, dtype=torch.bool)
    for x, w, out in zip(
        error.reshape(2, -1), counts.reshape(2, -1), flags.view(2, -1)
    ):
        order = x.argsort()
        threshold = x[order[torch.searchsorted(w[order].cumsum(0), w.sum() * 0.75)]]
        out.copy_(x > threshold)
    return flags


def binary_priorities(train, error, freq):
    visits = torch.arange(train.shape[1], 0, -1, dtype=torch.double).expand_as(train)
    counts = torch.bincount(train.flatten(), weights=visits.flatten(), minlength=V)
    return upper_quartile(error[0], freq[0]), upper_quartile(
        error[1], counts.repeat(2, 1)
    )


def budget(ids, priority, sp, vp):
    ids = ids.int().contiguous()
    b, n = ids.shape
    s, v = priority
    if s.shape != (4, V, V) or v.shape != (2, V) or any(x.is_cuda for x in (s, v, ids)):
        raise ValueError("Invalid CPU inputs")
    packed = s.dtype == torch.bool
    if packed != (v.dtype == torch.bool):
        raise ValueError("Mixed priority formats")
    if packed:
        s, v = [
            torch.from_numpy(np.packbits(x.numpy(), bitorder="little"))
            for x in priority
        ]
    else:
        s, v = [x.double().contiguous() for x in priority]
    writes = torch.empty(b, n, 128, dtype=torch.double)
    scores = torch.empty(b, n, V, dtype=torch.double)
    counts = torch.zeros(n, 3, dtype=torch.double)
    f = c.CDLL("build/partial.so").budget
    f.argtypes = [c.c_int] * 2 + [c.c_void_p] * 3 + [c.c_int] * 3 + [c.c_void_p] * 3
    if f(
        b,
        n,
        ids.data_ptr(),
        s.data_ptr(),
        v.data_ptr(),
        packed,
        sp,
        vp,
        counts.data_ptr(),
        writes.data_ptr(),
        scores.data_ptr(),
    ):
        raise ValueError("Invalid budget or prefix")
    widths = torch.arange(1, n + 1)
    for i, (width, pct) in enumerate(((2 * widths - 1, sp), (widths, vp))):
        if not torch.equal(counts[:, i], 2 * b * (width * pct // 100)):
            raise AssertionError("Read budget violated")
    a, r, m = counts.sum(0).tolist()
    return (
        scores.exp_(),
        writes,
        dict(
            scores=a / (2 * b * n * n),
            values=r / (b * n * (n + 1)),
            mass=m / (2 * b * n),
        ),
    )


def evaluate(ids, ref, masks, roles, error, freq, binary):
    rows = {}

    def record(name, p, traffic):
        row = behavior(p, ref, masks)
        row["traffic"] = traffic
        row["gain"] = paired(p, stock, ref, masks["miss"])
        rows[name] = row
        print(name, round(row["miss"]["top"] * 100, 2), flush=True)

    stock, _, t = run(ids, roles["shipped"])
    # Count literal pair exceptions on the actual evaluation prefixes.
    q = ids[:, :, None]
    pair = q * V + ids[:, None, :]
    exception = torch.zeros(V * V, dtype=torch.bool)
    exception[json.loads((SIM / "groups.json").read_text())["frequency"]["pairs"]] = (
        True
    )
    hit = exception[pair]
    base = float(
        (hit.tril().sum() + hit.tril(-1).sum()).item() / (ids.numel() * ids.shape[1])
    )
    record("shipped", stock, dict(scores=base, values=0, mass=0))
    p, _, t = run(ids, roles["split32"])
    record(
        "split32",
        p,
        dict(scores=base + t["extra_scores"], values=t["exact_values"], mass=t["mass"]),
    )
    arms = [
        ("error25", error, 25, 25),
        ("freq25", freq, 25, 25),
        ("scoreOnly", error, 25, 0),
        ("valueOnly", error, 0, 25),
    ]
    arms.extend((f"error{k}", error, k, k) for k in (0, 10, 50, 75, 100))
    arms.extend((f"freq{k}", freq, k, k) for k in (10, 50, 75))
    arms.append(("bit25", binary, 25, 25))
    for name, priority, sp, vp in arms:
        p, _, t = budget(ids, priority, sp, vp)
        record(name, p, t)
        if name == "error25":
            candidate = p
        if name == "freq25":
            control = p
            rows["error25"]["vs_frequency"] = paired(candidate, p, ref, masks["miss"])
        if name == "bit25":
            rows[name]["vs_frequency"] = paired(p, control, ref, masks["miss"])
            rows[name]["vs_error"] = paired(p, candidate, ref, masks["miss"])
    return dict(counts={k: int(v.sum()) for k, v in masks.items()}, scores=rows)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, group = inputs()
    data = tables(m, group)
    roles = policies(train, data, group)
    priorities_both = priorities(train, data)
    binary = binary_priorities(train, *priorities_both)
    results = {}
    for name, ids, ref, masks in reviews(m, train, 94000):
        print(name, flush=True)
        results[name] = evaluate(ids, ref, masks, roles, *priorities_both, binary)
        Path("build/partial.json").write_text(json.dumps(results))
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
