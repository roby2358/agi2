"""Select per-head recency windows on calibration TV, then review on fresh prefixes."""

import ctypes as c
import json
from itertools import product
from pathlib import Path
import torch
from rank import inputs, tables, V
from measure import priorities, budget
from study import run
from review_sets import reviews, predict
from hard_positions import paired, behavior

GRID = list(product(range(0, 9, 2), repeat=2))
EQUAL = (4, 4)


def key(cell):
    return "/".join(f"{12.5*x:g}" for x in cell)


def windows(ids, cell):
    ids = ids.cpu().int().contiguous()
    b, n = ids.shape
    counts = torch.zeros(2, n, 3, dtype=torch.double)
    writes = torch.empty(b, n, 128, dtype=torch.double)
    lp = torch.empty(b, n, V, dtype=torch.double)
    f = c.CDLL("build/partial.so").windows
    f.argtypes = [c.c_int, c.c_int, c.c_void_p, c.c_int, c.c_int] + [c.c_void_p] * 3
    if f(
        b, n, ids.data_ptr(), *cell, counts.data_ptr(), writes.data_ptr(), lp.data_ptr()
    ):
        raise ValueError("Bad prefix or share")
    width = torch.arange(1, n + 1)
    for i, w in enumerate((2 * width - 1, width)):
        if not torch.equal(counts[:, :, i].sum(0), 2 * b * (w // 4)):
            raise AssertionError("Unequal budget")
    stats = dict(
        scores=(counts[:, :, 0].sum(1) / (b * n * n)).tolist(),
        values=(counts[:, :, 1].sum(1) / (b * n * (n + 1) / 2)).tolist(),
        mass=(counts[:, :, 2].mean(1) / b).tolist(),
    )
    return lp.exp_(), writes, stats


def select(tv, cells):
    return min(cells, key=lambda x: (tv[x], sum(abs(i - 4) for i in x), x))


def calibrate(m, ids, cells=GRID):
    ref = predict(m, ids)
    tv = {}
    for cell in cells:
        p, _, _ = windows(ids, cell)
        tv[cell] = float((p - ref).abs().sum(-1).mean() / 2)
        print(key(cell), round(tv[cell], 6), flush=True)
    return tv, select(tv, cells), select(tv, [c for c in cells if c[0] == c[1]])


def evaluate(ids, ref, masks, chosen, common, error):
    rows = {}
    equal, _, stats = windows(ids, EQUAL)
    rows[key(EQUAL)] = dict(**behavior(equal, ref, masks), **stats)
    keep = {EQUAL: equal}
    for cell in GRID:
        if cell == EQUAL:
            continue
        p, _, stats = windows(ids, cell)
        row = dict(**behavior(p, ref, masks), **stats)
        row["vs_equal"] = paired(p, equal, ref, masks["miss"])
        rows[key(cell)] = row
        if cell in (chosen, common):
            keep[cell] = p
        print(key(cell), round(100 * row["miss"]["top"], 2), flush=True)
    full = budget(ids, error, 25, 25)[0]
    stock = run(ids, torch.zeros(V, dtype=torch.uint8))[0]
    comparisons = {}
    for label, a, b in (
        ("selected_equal", keep[chosen], equal),
        ("selected_common", keep[chosen], keep[common]),
        ("equal_full", equal, full),
        ("equal_shipped", equal, stock),
    ):
        comparisons[label] = {k: paired(a, b, ref, mask) for k, mask in masks.items()}
    return dict(
        counts={k: int(v.sum()) for k, v in masks.items()},
        grid=rows,
        full=behavior(full, ref, masks),
        shipped=behavior(stock, ref, masks),
        comparisons=comparisons,
    )


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, g = inputs()
    tv, chosen, common = calibrate(m, train[:96])
    frozen = dict(
        tv={key(k): x for k, x in tv.items()}, chosen=key(chosen), common=key(common)
    )
    Path("build/selection.json").write_text(json.dumps(frozen, indent=2))
    print("selected", chosen, common, flush=True)
    out = dict(calibration=frozen)
    error = priorities(train, tables(m, g))[0]
    for name, ids, ref, masks in reviews(m, train, 96000):
        print(name, flush=True)
        out[name] = evaluate(ids, ref, masks, chosen, common, error)
        Path("build/partial.json").write_text(json.dumps(out))
    Path("results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
