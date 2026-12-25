"""Compare shared expressions at a fixed value coefficient budget."""

from pathlib import Path
import json
import torch
from review_sets import load, reviews
from compiler import fit, original_values
from structural import augmented
from shared import mix
from address import raw
from hard_positions import behavior, paired
from probe import relative


def centers(x, k):
    rng = torch.Generator().manual_seed(91003)
    means = x[torch.randperm(len(x), generator=rng)[:k]].clone()
    for _ in range(20):
        dist = torch.cdist(x, means)
        label = dist.argmin(1)
        count = label.bincount(minlength=k)
        updated = (
            torch.zeros_like(means).index_add_(0, label, x)
            / count.clamp_min(1)[:, None]
        )
        empty = count == 0
        updated[empty] = x[dist.amin(1).topk(int(empty.sum())).indices]
        means = updated
    return means


def features(x, mode, basis, scale):
    if mode == "C":
        z = x @ basis
        return torch.cat([z[..., :48], z[..., 48:].relu()], -1)
    if mode in ("B", "C-linear"):
        return x @ basis
    dist = torch.cdist(x[..., :128], basis).square()
    if mode == "D":
        return torch.nn.functional.one_hot(dist.argmin(-1), len(basis)).double()
    return (-dist / scale).softmax(-1)


def build(model, old, ids):
    x = old.w["embed"][ids]
    states = [x, old(ids)[1][1]]
    source = torch.cat([augmented(v).flatten(0, 1) for v in states])
    target = torch.cat(
        [
            original_values(old.w, v, ids, i).transpose(1, 2).reshape(-1, 256)
            for i, v in enumerate(states)
        ]
    )
    affine = model.block.values.transpose(0, 1).reshape(129, 256)
    u = torch.linalg.svd(affine, full_matrices=False).U
    nonlinear = torch.nn.functional.pad(model.block.recognize[:, :37], (0, 0, 0, 1))
    prototypes = centers(source[:, :128], 85)
    nearest = (
        torch.cdist(source[:, :128], prototypes).square().topk(2, largest=False).values
    )
    scale = float(nearest[:, 1].median() / 4)
    rules = {}
    for mode, basis in [
        ("B", u[:, :85]),
        ("C", torch.cat([u[:, :48], nonlinear], 1)),
        ("C-linear", torch.cat([u[:, :48], nonlinear], 1)),
        ("D", prototypes),
        ("E", prototypes),
    ]:
        acts = features(source, mode, basis, scale)
        rules[mode] = (basis, scale, fit(acts, target))
    return rules


def values(model, old, ids, x, i, rules, name):
    if name == "A":
        return model.block.value(x)
    if name == "F":
        return original_values(old.w, x, ids, i)
    basis, scale, out = rules[name]
    v = features(augmented(x), name, basis, scale) @ out
    return v.reshape(*ids.shape, 2, 128).transpose(1, 2)


def review(model, old, rules, ids, ref, masks):
    block = model.block
    initial = model.w["embed"][ids]
    states = [initial, old(ids)[1][1]]
    weights = [
        mix(raw(old.w, y, ids, i), old.w["position"]) for i, y in enumerate(states)
    ]
    rows = {}
    base = model(ids)
    for name in (*"ABCDEF", "C-linear"):
        x = initial
        errors = []
        for i, y in enumerate(states):
            target = weights[i] @ original_values(old.w, y, ids, i)
            actual = weights[i] @ values(model, old, ids, y, i, rules, name)
            errors.append(
                dict(
                    joint=relative(actual.sum(1), target.sum(1)),
                    heads=[relative(actual[:, h], target[:, h]) for h in range(2)],
                )
            )
            mid = x + (
                block.address(x) @ values(model, old, ids, x, i, rules, name)
            ).sum(1)
            x = mid + block.activation(mid) @ block.express
        p = model.decode(ids, x)
        if name == "A":
            torch.testing.assert_close(p, base, atol=1e-10, rtol=0)
        row = behavior(p, ref, masks)
        row.update(errors=errors, gain=paired(p, base, ref, masks["miss"]))
        if name == "C":
            nonlinear = p
        if name == "C-linear":
            row["relu_gain"] = paired(nonlinear, p, ref, masks["miss"])
        rows[name] = row
        print(name, row["miss"]["top"], row["gain"], flush=True)
    return dict(counts={k: int(v.sum()) for k, v in masks.items()}, arms=rows)


@torch.no_grad()
def main():
    model, m, train = load()
    old = torch.jit.load("../ex88/build/loop.pt")
    rules = build(model, old, train[:192])
    results = {"temperature": rules["E"][1]}
    for name, ids, ref, masks in reviews(m, train, 91000):
        results[name] = review(model, old, rules, ids, ref, masks)
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
