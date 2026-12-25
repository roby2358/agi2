"""Selective exact first-layer operations with an unchanged C continuation."""

import ctypes as c
import json
from pathlib import Path
import torch
from hard_positions import behavior, paired
from rank import SIM, V, inputs, tables
from review_sets import reviews


def losses(data, group):
    (_, scores), (_, values) = data
    basis = torch.tensor(
        json.loads((SIM / "value_basis.json").read_text()), dtype=torch.double
    )
    pair = scores.square().sum(0)
    pair.view(-1)[group["pairs"]] = 0
    residual = values - (values @ basis.mT) @ basis
    return pair, residual.square().sum((0, 2))


def policies(train, data, group):
    freq = torch.bincount(train.flatten(), minlength=V).double()
    freq /= freq.sum()
    pair, energy = losses(data, group)
    address = freq * ((pair + pair.T) @ freq)
    value = freq * energy
    shared = address / address.sum() + value / value.sum()

    def gate(a, v, k=32):
        mask = torch.zeros(V, dtype=torch.uint8)
        for bit, score in [(1, a), (2, v)]:
            if score is not None:
                mask[score.argsort(descending=True, stable=True)[:k]] |= bit
        return mask

    rng = torch.Generator().manual_seed(93003)
    arms = dict(
        shipped=gate(None, None),
        split32=gate(address, value),
        address=gate(address, None),
        value=gate(None, value),
        frequency=gate(freq, freq),
        shared=gate(shared, shared),
        split16=gate(address, value, 16),
        split64=gate(address, value, 64),
        exact0=gate(freq, freq, V),
    )
    for i in range(5):
        arms[f"random{i}"] = gate(
            torch.rand(V, generator=rng), torch.rand(V, generator=rng)
        )
    return arms


def run(ids, roles):
    if roles.shape != (V,) or roles.dtype != torch.uint8:
        raise ValueError("Expected one byte per vocabulary entry")
    b, n = ids.shape
    ids = ids.int().contiguous()
    roles = roles.contiguous()
    counts = torch.zeros(5, dtype=torch.double)
    writes = torch.empty(b, n, 128, dtype=torch.double)
    scores = torch.empty(b, n, V, dtype=torch.double)
    f = c.CDLL("build/partial.so").partial
    f.argtypes = [c.c_int, c.c_int] + [c.c_void_p] * 5
    if f(b, n, *(t.data_ptr() for t in (ids, roles, counts, writes, scores))):
        raise ValueError("Invalid inputs")
    total, extra, reads, full, mass = counts.tolist()
    traffic = dict(
        extra_scores=extra / total, exact_values=full / reads, mass=mass / (2 * b * n)
    )
    return scores.exp_(), writes, traffic


def review(ids, ref, masks, arms):
    out = {}
    for name, roles in arms.items():
        p, _, traffic = run(ids, roles)
        if name == "shipped":
            stock = p
        if name == "split32":
            candidate = p
        row = behavior(p, ref, masks)
        row["traffic"] = traffic
        row["gain"] = paired(p, stock, ref, masks["miss"])
        row["split_minus_arm"] = (
            paired(candidate, p, ref, masks["miss"]) if name != "shipped" else None
        )
        out[name] = row
        print(name, round(100 * row["miss"]["top"], 2), flush=True)
    out["shipped"]["split_minus_arm"] = out["split32"]["gain"]
    return dict(counts={k: int(v.sum()) for k, v in masks.items()}, scores=out)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m, train, group = inputs()
    arms = policies(train, tables(m, group), group)
    result = dict(vocab=m.vocab, roles={k: v.tolist() for k, v in arms.items()})
    for name, ids, ref, masks in reviews(m, train, 93000):
        print(name, flush=True)
        result[name] = review(ids, ref, masks, arms)
    Path("results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
