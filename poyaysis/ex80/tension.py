"""Factorial second-layer interventions with balanced near and far cues."""

import json
from pathlib import Path

import numpy as np

from intertwine import Daughter, draw, first, rms_norm, torch, update

FAMILIES = ("火暖雪寒", "夜星朝日", "春花秋霜", "來入去離")
CUES = "".join(FAMILIES)


def pair_types():
    i, j = np.where(~np.eye(len(CUES), dtype=bool))
    labels = np.where(
        i // 4 != j // 4, "unrelated", np.where(i // 2 == j // 2, "similar", "contrast")
    )
    return i, j, labels


def states(m, ids):
    r = first(m, ids)
    h = rms_norm(r)
    return r, update(m, h, 1, 0), update(m, h, 1, 1)


def feed(m, x):
    return x + (rms_norm(x) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T


def logits(m, h, prefix):
    return torch.cat(
        [
            h @ m.unembed.T + m.W["bias"][prefix.shape[1]],
            m._scores(torch.cat([prefix, h[:, None]], 1), "pointer", 2)[:, -1],
        ],
        1,
    )


def prob(ids, z):
    p = z.softmax(1)
    return p[:, :384].clone().scatter_add_(1, ids, p[:, 384:])


def half(x):
    return x.abs().sum(1) / 2


def intervene(m, ids, base, a, b, verify):
    r, u, v = base
    prefix = rms_norm(feed(m, (r + u + v)[:, :-1]))
    x = r[:, -1]
    y = [feed(m, z) for z in (x, x + a, x + b, x + a + b)]
    z = [logits(m, rms_norm(t), prefix) for t in y]
    p = [prob(ids, t) for t in z]
    if verify:
        torch.testing.assert_close(p[3], m.forward(ids)[:, -1].exp())
    add_y = y[1] + y[2] - y[0]
    add_z = z[1] + z[2] - z[0]
    p_no_ff = prob(ids, logits(m, rms_norm(add_y), prefix))
    p_add = prob(ids, add_z)
    none, local, broad, both = [t.argmax(1) for t in p]
    distinct = (both != local) & (both != broad)
    metrics = {
        "interaction": half(p[3] - p[1] - p[2] + p[0]),
        "softmax_only": half(p_add - p[1] - p[2] + p[0]),
        "ff_effect": half(p[3] - p_no_ff),
        "norm_pointer_effect": half(p_no_ff - p_add),
        "ff_relative": (y[3] - add_y).norm(dim=1)
        / ((y[1] - y[0]).norm(dim=1) + (y[2] - y[0]).norm(dim=1)),
        "new_winner": distinct & (both != none),
        "new_requires_ff": distinct & (both != none) & (both != p_no_ff.argmax(1)),
        "ff_flips": both != p_no_ff.argmax(1),
        "local_removed": both != broad,
        "broad_removed": both != local,
        "both_removed": both != none,
        "head_disagreement": local != broad,
        "both_match_local": both == local,
        "both_match_broad": both == broad,
        "neither_of_two": distinct,
    }

    return metrics, (p[0], p[1], p[2], p[3], p_no_ff, p_add)


def measure(m, ids, base, a, b, verify):
    return intervene(m, ids, base, a, b, verify)[0]


def donors(m, rows, tokens):
    variants = rows.repeat_interleave(len(tokens), 0)
    variants[:, -2] = tokens.repeat(len(rows))
    a = states(m, variants)[1][:, -1].reshape(len(rows), len(tokens), -1)
    variants[:, -2] = rows[:, -2].repeat_interleave(len(tokens))
    variants[:, -8] = tokens.repeat(len(rows))
    b = states(m, variants)[2][:, -1].reshape(len(rows), len(tokens), -1)
    return a, b


def trial(m, rows, tokens, transplant):
    i, j, _ = pair_types()
    ids = rows.repeat_interleave(len(i), 0)
    if transplant:
        a, b = donors(m, rows, tokens)
        base = tuple(t.repeat_interleave(len(i), 0) for t in states(m, rows))
        return measure(
            m, ids, base, a[:, i].flatten(0, 1), b[:, j].flatten(0, 1), False
        )
    ids[:, -2] = tokens[i].repeat(len(rows))
    ids[:, -8] = tokens[j].repeat(len(rows))
    base = states(m, ids)
    return measure(m, ids, base, base[1][:, -1], base[2][:, -1], True)


def summarize(blocks):
    _, _, labels = pair_types()
    result = {}
    for k in blocks[0]:
        values = (
            torch.cat([b[k] for b in blocks]).double().numpy().reshape(-1, len(labels))
        )
        means = {
            c: values[:, labels == c].mean(1)
            for c in ("similar", "contrast", "unrelated")
        }
        row = {c: float(v.mean()) for c, v in means.items()}
        for c in ("similar", "unrelated"):
            delta = means["contrast"] - means[c]
            boot = np.random.default_rng(8111).choice(delta, (4000, len(delta))).mean(1)
            row["vs_" + c] = [
                float(delta.mean()),
                *np.quantile(boot, [0.025, 0.975]).tolist(),
            ]
        result[k] = row
    return result


def main():
    m = Daughter.load("../ex76")
    rows = draw(m, 8110, 96)[:, :16]
    tokens = torch.tensor([m.id[c] for c in CUES])
    base = states(m, rows)
    unedited = measure(m, rows, base, base[1][:, -1], base[2][:, -1], True)
    out = {"unedited": {k: v.double().mean().item() for k, v in unedited.items()}}
    for name, mode in [("transplant", True), ("joint", False)]:
        out[name] = summarize([trial(m, b, tokens, mode) for b in rows.split(2)])
        print(name, out[name]["interaction"], flush=True)
    Path("tension.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
