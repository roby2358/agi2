"""Compress within-group writes while keeping both addressing policies fixed."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rank import inputs, tables
from head_report import maps, finish, rel, Simulator
from hard_positions import (
    stream,
    balanced,
    fit,
    predict,
    lookup,
    states,
    final,
    subsets,
    behavior,
)

RANKS = (1, 2, 4, 8, 16, 32, 64)


def factors(x):
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    return u * s.unsqueeze(-2), v


def truncate(parts, k):
    left, right = parts
    return left[..., :k] @ right[..., :k, :]


def programs(data, group):
    base, delta = data[1]
    keep = torch.zeros(384, dtype=torch.bool)
    keep[group["characters"]] = True
    yield "shipped", 8192, base + delta * keep[:, None]
    yield "exact-values", 98304, base + delta
    separate = factors(delta)
    for k in RANKS:
        yield f"rank{k}", 1024 * k, base + truncate(separate, k)
    joined = truncate(factors(torch.cat(delta.unbind(), dim=1)), 12)
    yield "shared-code", 7680, base + torch.stack(joined.chunk(2, dim=1))
    stacked = truncate(factors(delta.flatten(0, 1)), 9)
    yield "shared-output", 8064, base + stacked.reshape_as(delta)
    for i in range(2):
        approx = delta.clone()
        approx[i] = truncate(separate, 8)[i]
        yield f"compress-{i}", 53248, base + approx
    g = torch.Generator().manual_seed(87003)
    u = torch.linalg.qr(torch.randn(2, 128, 8, dtype=delta.dtype, generator=g)).Q
    yield "random8", 8192, base + (delta @ u) @ u.transpose(1, 2)


def interval(change, mask):
    totals = (change * mask).sum(1).numpy()
    count = mask.sum(1).numpy()
    rows = np.random.default_rng(87004).integers(len(count), size=(2000, len(count)))
    samples = totals[rows].sum(1) / count[rows].sum(1)
    return [
        float(totals.sum() / count.sum()),
        *np.quantile(samples, [0.025, 0.975]).tolist(),
    ]


def writes(weights, values, ids):
    return torch.stack([a @ v[ids] for a, v in zip(weights, values)])


def review(m, ids, table, data, group):
    x, _, a = states(m, ids)
    ref = final(m, ids, x, a)
    cut = final(m, ids, x, torch.zeros_like(a))
    masks = subsets(ref, lookup(table, ids)[0], cut)
    masks = {k: masks[k] for k in ("all", "miss", "both")}
    weights = [maps(m, ids, data, group, i)[0][0] for i in range(2)]
    truth = writes(weights, sum(data[1]), ids)
    scores = {}
    hits = {}
    for name, cost, values in programs(data, group):
        h = writes(weights, values, ids)
        p = finish(ids, h.sum(0))
        if name == "shipped":
            torch.testing.assert_close(p, Simulator()(ids, 4)[2], atol=1e-10, rtol=0)
        hits[name] = (p.argmax(-1) == ref.argmax(-1)).double()
        row = behavior(p, ref, masks)
        row["cost"] = cost
        for key, mask in masks.items():
            row[key]["error"] = [rel(y[mask], z[mask]) for y, z in zip(h, truth)]
            row[key]["gain"] = interval(hits[name] - hits["shipped"], mask)
        scores[name] = row
        print(name, *(round(row[k]["top"] * 100, 2) for k in masks), flush=True)
    gap = hits["exact-values"] - hits["shipped"]
    gain = hits["rank8"] - hits["shipped"]
    for key, mask in masks.items():
        scores["rank8"][key]["margin"] = interval(gain - 0.8 * gap, mask)
        for other in ("shared-code", "shared-output"):
            scores[other][key]["vs_rank8"] = interval(hits[other] - hits["rank8"], mask)
    return dict(counts={k: int(v.sum()) for k, v in masks.items()}, scores=scores)


def probe(delta, original, labels, vocab):
    # Exclude zero residuals (including singleton groups) from both sides.
    index = (original.norm(dim=1) > 1e-10).nonzero().flatten().numpy()
    x = torch.nn.functional.normalize(delta[index], dim=1)
    cos = x @ x.T
    cos.fill_diagonal_(-torch.inf)
    near = cos.argmax(1).numpy()
    ref = torch.nn.functional.normalize(original[index], dim=1)
    original_near = (ref @ ref.T).fill_diagonal_(-torch.inf).argmax(1).numpy()
    classes = json.loads(Path("../ex80/categories.json").read_text())
    names = {c: k for k, chars in classes.items() for c in chars}
    cats = np.array([names[vocab[i]] for i in index])
    group = np.asarray(labels)[index]
    rng = np.random.default_rng(87005)
    shuffled = np.tile(cats, (2000, 1))
    for g in np.unique(group):
        loc = group == g
        shuffled[:, loc] = rng.permuted(shuffled[:, loc], axis=1)
    rates = (shuffled == shuffled[:, near]).mean(1)
    best = cos.amax(1).argsort(descending=True).tolist()
    examples = []
    for i in best:
        pair = vocab[index[i]] + vocab[index[near[i]]]
        if pair[::-1] not in examples:
            examples.append(pair)
        if len(examples) == 8:
            break
    return dict(
        n=len(index),
        preserved=float((near == original_near).mean()),
        match=float((cats == cats[near]).mean()),
        null=float(rates.mean()),
        interval=np.quantile(rates, [0.025, 0.975]).tolist(),
        examples=examples,
    )


def neighbors(m, data, group):
    base, delta = data[1]
    return {
        name: [
            probe(d, ref, group["labels"], m.vocab)
            for d, ref in zip(values - base, delta)
        ]
        for name, _, values in programs(data, group)
        if name
        in (
            "rank8",
            "rank16",
            "rank32",
            "rank64",
            "exact-values",
            "shared-code",
            "shared-output",
        )
    }


def evaluate(m, train, group, data):
    table = fit(train, predict(m, train))
    result = {}
    for corpus, ids in (
        ("poems", stream(m, 87000, 2)),
        ("balanced", balanced(87002, 48)),
    ):
        assert not set(map(tuple, ids.tolist())) & set(map(tuple, train.tolist()))
        result[corpus] = review(m, ids, table, data, group)
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--neighbors", action="store_true", help="Update probes on a completed run"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    m, train, group = inputs()
    data = tables(m, group)
    result = (
        json.loads(Path("results.json").read_text())
        if args.neighbors
        else evaluate(m, train, group, data)
    )
    result["neighbors"] = neighbors(m, data, group)
    Path("results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
