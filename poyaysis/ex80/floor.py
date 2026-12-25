"""How much of Daughter's top choice do the last one or two characters explain?"""

import json
from pathlib import Path

from data import Daughter, balanced, draw, torch
from induction import interval

V = 384
CUTS = {
    "no_second_layer_heads": [1],
    "no_first_layer_heads": [0],
    "no_heads": [0, 1],
}


def predict(m, ids):
    return torch.cat([m.forward(x).exp() for x in ids.split(32)])


def pairs(ids):
    """Previous and current character as one key. V marks a missing predecessor."""
    before = torch.cat([ids.new_full((len(ids), 1), V), ids[:, :-1]], 1)
    return before * V + ids


def fit(ids, p):
    """Average predictions by character, then by pair, shrinking sparse entries."""
    p = p.reshape(-1, V)
    c = ids.reshape(-1)
    one = p.new_zeros(V, V).index_add_(0, c, p) + 4 * p.mean(0)
    one /= torch.bincount(c, minlength=V)[:, None] + 4
    keys, index = pairs(ids).reshape(-1).unique(return_inverse=True)
    two = p.new_zeros(len(keys), V).index_add_(0, index, p) + 2 * one[keys % V]
    two /= torch.bincount(index)[:, None] + 2
    return one, keys, two


def lookup(table, ids):
    """Use the pair when the fit data had it, otherwise the last character."""
    one, keys, two = table
    k = pairs(ids)
    i = torch.searchsorted(keys, k).clamp(max=len(keys) - 1)
    seen = keys[i] == k
    return torch.where(seen[..., None], two[i], one[ids]), seen


def without(m, layers):
    """Zero both heads' output matrices in the given layers."""
    w = dict(m.W)
    for l in layers:
        for h in range(2):
            name = f"layers.{l}.heads.{h}.o"
            w[name] = torch.zeros_like(w[name])
    return Daughter(w, {"config": m.c, "vocab": m.vocab})


def main():
    m = Daughter.load("../ex76")
    # The same 768 sequences as build/fit.npz.
    train = torch.cat([draw(m, 8000 + i, 96) for i in range(8)])
    p = predict(m, train)
    table = fit(train, p)
    stop = p.reshape(-1, V).mean(0)
    streams = {
        "poems": torch.cat([draw(m, 8900 + i, 96) for i in range(2)]),
        "balanced": balanced(8902, 48),
    }
    results = {"constant_choice": m.vocab[int(stop.argmax())]}
    for name, ids in streams.items():
        ref = predict(m, ids)
        two, seen = lookup(table, ids)
        arms = {
            "constant": stop.expand_as(ref),
            "last_character": table[0][ids],
            "last_two": two,
            **{k: predict(without(m, v), ids) for k, v in CUTS.items()},
        }
        row = results[name] = {"pairs_seen": seen.double().mean().item()}
        for arm, q in arms.items():
            hits = (q.argmax(-1) == ref.argmax(-1)).double().mean(1)
            tv = (q - ref).abs().sum(-1).mean().item() / 2
            row[arm] = {"agreement": interval(hits), "tv": tv}
            print(f"{name:9}{arm:23}{hits.mean():.2%}  TV {tv:.4f}", flush=True)
    Path("floor.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
