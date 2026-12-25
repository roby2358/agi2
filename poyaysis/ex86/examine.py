"""Replay the frozen selections in the signed C simulator on unseen prompts."""

import ctypes as c
import json
from pathlib import Path
import torch
from rank import inputs, V
from hard_positions import (
    stream,
    balanced,
    fit,
    predict,
    lookup,
    states,
    final,
    behavior,
    subsets,
    paired,
)


def mask(items, n):
    if items is None:
        return torch.ones(n, dtype=torch.uint8)
    result = torch.zeros(n, dtype=torch.uint8)
    result[items] = 1
    return result


class Engine:
    def __init__(self):
        lib = c.CDLL(str(Path("build/masks.so").resolve()))
        self.select = lib.select_mask
        self.select.argtypes = [c.c_void_p, c.c_void_p]
        self.select.restype = None
        self.trace = lib.trace_batch
        self.trace.argtypes = [
            c.c_int,
            c.c_int,
            c.c_void_p,
            c.c_int,
            c.c_int,
            c.c_void_p,
            c.c_void_p,
        ]

    def run(self, ids, selection=None, restore=0):
        ids = ids.int().contiguous()
        b, n = ids.shape
        if selection is not None:
            pairs = mask(selection[0], V * V)
            values = mask(selection[1], V)
            self.select(pairs.data_ptr(), values.data_ptr())
        rows = torch.empty(b, 5, n, 128, dtype=torch.double)
        p = torch.empty(b, n, V, dtype=torch.double)
        if self.trace(b, n, ids.data_ptr(), restore, 0, rows.data_ptr(), p.data_ptr()):
            raise ValueError("Invalid input")
        return rows[:, 0].clone(), p.exp_()


def cases(masks):
    old, values = masks["shipped"]
    pairs, new = masks["downstream"]
    return {
        **masks,
        "pairs_only": [pairs, values],
        "values_only": [old, new],
        "all_pairs": [None, values],
        "all_values": [old, None],
        "exact_first_attention": [None, None],
    }


def review(m, ids, table, engine, masks):
    x, _, a = states(m, ids)
    ref = final(m, ids, x, a)
    cut = final(m, ids, x, torch.zeros_like(a))
    two, _ = lookup(table, ids)
    groups = subsets(ref, two, cut)
    groups = {k: groups[k] for k in ("all", "miss", "both")}
    exact, check = engine.run(ids, restore=15)
    torch.testing.assert_close(check, ref, atol=1e-10, rtol=0)
    choices = {}
    scores = {}
    for name, selection in cases(masks).items():
        state, p = engine.run(ids, selection)
        result = behavior(p, ref, groups)
        err = (state - exact).square().sum(-1)
        norm = (exact - m.embed[ids]).square().sum(-1)
        for key, subset in groups.items():
            result[key]["write_error"] = float(
                (err[subset].sum() / norm[subset].sum()).sqrt()
            )
            if choices:
                result[key]["gain"] = paired(p, choices["shipped"], ref, subset)
            if name == "downstream":
                result[key]["vs_local"] = paired(p, choices["local"], ref, subset)
        if name in ("shipped", "local"):
            choices[name] = p
        scores[name] = result
        print(name, *(round(result[k]["top"] * 100, 2) for k in groups), flush=True)
    return dict(counts={k: int(v.sum()) for k, v in groups.items()}, scores=scores)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, group = inputs()
    masks = json.loads(Path("masks.json").read_text())
    assert masks["shipped"] == [group["pairs"], group["characters"]]
    engine = Engine()
    _, stock = engine.run(train[:2])
    torch.testing.assert_close(
        stock, engine.run(train[:2], masks["shipped"])[1], atol=0, rtol=0
    )
    table = fit(train, predict(m, train))
    output = {}
    seen = set(map(tuple, train.tolist()))
    for corpus, ids in (
        ("poems", stream(m, 86000, 2)),
        ("balanced", balanced(86002, 48)),
    ):
        rows = set(map(tuple, ids.tolist()))
        assert not seen & rows
        seen.update(rows)
        output[corpus] = review(m, ids, table, engine, masks)
    Path("results.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
