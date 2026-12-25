"""Common frozen calibration and held-out comparisons for ex91–92."""

import torch
from rank import inputs
from hard_positions import (
    stream,
    balanced,
    fit,
    predict,
    lookup,
    states,
    final,
    subsets,
)


def load():
    torch.set_num_threads(2)
    model = torch.jit.load("../ex90/build/structural.pt")
    m, train, _ = inputs()
    return model, m, train


def reviews(m, train, seed):
    table = fit(train, predict(m, train))
    for name, ids in (
        ("poems", stream(m, seed, 2)),
        ("balanced", balanced(seed + 2, 48)),
    ):
        assert not set(map(tuple, train.tolist())) & set(map(tuple, ids.tolist()))
        x, _, a = states(m, ids)
        ref = final(m, ids, x, a)
        masks = subsets(
            ref, lookup(table, ids)[0], final(m, ids, x, torch.zeros_like(a))
        )
        yield name, ids, ref, {k: masks[k] for k in ("all", "miss", "both")}
