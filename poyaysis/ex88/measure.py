"""Run the serialized program and compare both teachers at fixed prefixes."""

import json
from pathlib import Path
import torch
from rank import inputs
from boundaries import trace, STAGES
from common_scores import Simulator
from hard_positions import (
    stream,
    balanced,
    behavior,
    lookup,
    fit,
    predict,
    states,
    final,
    subsets,
)


def compare(program, ids, ref, masks):
    rows, stock = trace(ids, 0, 0)
    torch.testing.assert_close(stock, Simulator()(ids, 4)[2], atol=1e-12, rtol=0)
    p, layers = program(ids)
    errors = {
        k: float((layers[i] - rows[:, i]).abs().max()) for i, k in enumerate(STAGES)
    }
    errors["probabilities"] = float((p - stock).abs().max())
    if max(errors.values()) >= 1e-9 or not torch.equal(p.argmax(-1), stock.argmax(-1)):
        raise ValueError(errors)
    out = dict(
        errors=errors, counts={k: int(v.sum()) for k, v in masks.items()}, runs={}
    )
    for name, steps, start, toggle in [
        ("01", 2, 0, True),
        ("0", 1, 0, True),
        ("010", 3, 0, True),
        ("0101", 4, 0, True),
        ("01010101", 8, 0, True),
        ("00", 2, 0, False),
        ("11", 2, 1, False),
        ("10", 2, 1, True),
    ]:
        q, h = program(ids, steps, start, toggle)
        result = behavior(q, ref, masks)
        result["vs_sim"] = behavior(q, stock, masks)["all"]
        result["state_rms"] = float(h[-1].square().mean().sqrt())
        out["runs"][name] = result
        print(name, result["all"]["top"], result["miss"]["top"], flush=True)
    return out


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    program = torch.jit.load("build/loop.pt")
    m, train, _ = inputs()
    table = fit(train, predict(m, train))
    result = {"scalars": {k: t.numel() for k, t in program.w.items()}}
    for name, ids in (
        ("poems", stream(m, 88000, 2)),
        ("balanced", balanced(88002, 48)),
    ):
        assert not set(map(tuple, train.tolist())) & set(map(tuple, ids.tolist()))
        x, _, a = states(m, ids)
        ref = final(m, ids, x, a)
        groups = subsets(
            ref, lookup(table, ids)[0], final(m, ids, x, torch.zeros_like(a))
        )
        result[name] = compare(
            program, ids, ref, {k: groups[k] for k in ("all", "miss", "both")}
        )
        print(name, result[name]["errors"], flush=True)
    Path("results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
