"""Substitute a character, transplant one head's update, measure the output."""

import json
from pathlib import Path

import numpy as np

from data import Daughter, balanced, draw, torch

from prepare import rms_norm  # isort: skip

GROUPS = [
    "春夏秋冬",
    "風雨雪霜",
    "我你他她",
    "紅白青黃",
    "一二三四",
    "花葉枝樹",
    "朝夕夜晚",
]


def forward(m, ids, patch):
    w = m.W
    x = m.embed[ids]
    updates = []
    routes = []
    for layer in range(2):
        h = rms_norm(x)
        add = 0
        for head in range(2):
            name = f"layers.{layer}.heads.{head}"
            a = m._scores(h, name, head).softmax(-1)
            u = a @ (h @ w[name + ".v"].T) @ w[name + ".o"].T
            if len(updates) in patch:
                u = patch[len(updates)]
            updates.append(u)
            routes.append(a[:, -1])
            add = add + u
        x = x + add
        x = (
            x
            + (rms_norm(x) @ w[f"layers.{layer}.first"].T).relu()
            @ w[f"layers.{layer}.second"].T
        )
    h = rms_norm(x)
    logits = h[:, -1] @ m.unembed.T + w["bias"][ids.shape[1] - 1]
    both = torch.cat([logits, m._scores(h, "pointer", 2)[:, -1]], 1).softmax(1)
    return (
        both[:, :384].clone().scatter_add_(1, ids, both[:, 384:]),
        updates,
        torch.stack(routes),
    )


def distances(m, contexts, lag):
    # Vary one token through the entire vocabulary in identical surroundings.
    signatures = []
    for row in contexts:
        ids = row.repeat(384, 1)
        ids[:, -1 - lag] = torch.arange(384)
        _, updates, _ = forward(m, ids, {})
        signatures.append(torch.stack([u[:, -1] for u in updates]))
    responses = torch.cat(signatures, 2)
    return torch.cdist(responses, responses).numpy()


def clusters(d, k):
    # Average linkage, deterministic tie breaking.
    groups = [[i] for i in range(len(d))]
    d = d.copy()
    np.fill_diagonal(d, np.inf)
    for _ in range(len(d) - k):
        i, j = np.unravel_index(d.argmin(), d.shape)
        a, b = len(groups[i]), len(groups[j])
        d[i] = d[:, i] = (a * d[i] + b * d[j]) / (a + b)
        d[j] = d[:, j] = d[i, i] = np.inf
        groups[i].extend(groups[j])
        groups[j] = []
    labels = np.empty(len(d), int)
    for label, g in enumerate(filter(bool, groups)):
        labels[g] = label
    return labels


def tv(a, b):
    return (a - b).abs().sum(-1) * 0.5


def probe(m, contexts, pairs, lag):
    a, b = torch.tensor(pairs).T
    ids = contexts.repeat(len(a), 1)
    ids[:, -1 - lag] = a.repeat_interleave(len(contexts))
    other = ids.clone()
    other[:, -1 - lag] = b.repeat_interleave(len(contexts))
    return contrast(m, ids, other)


def contrast(m, ids, other):
    p, _, r = forward(m, ids, {})
    torch.testing.assert_close(p, m.forward(ids)[:, -1].exp())
    q, u, s = forward(m, other, {})
    effects = [tv(p, forward(m, ids, {i: v})[0]).mean().item() for i, v in enumerate(u)]
    return {
        "route_tv": tv(r, s).mean(1).tolist(),
        "patch_tv": effects,
        "full_tv": tv(p, q).mean().item(),
    }


def main():
    m = Daughter.load("../ex76")
    train = torch.tensor(np.load("build/fit.npz")["ids"][:24, :16])
    groups = np.array([[m.id[c] for c in g] for g in GROUPS])
    contrasts = {g: list(zip(row, np.roll(row, -1))) for g, row in zip(GROUPS, groups)}
    contrasts["cross"] = list(
        zip(groups.flatten(), np.roll(groups, -1, axis=0).flatten())
    )
    out = {}
    maps = []
    for lag in [1, 7]:
        ds = distances(m, train, lag)
        labels = np.array([clusters(d, 64) for d in ds])
        maps.append(labels)
        ctx = torch.tensor(np.load("build/select.npz")["ids"][:24, :16])
        out[lag] = {g: probe(m, ctx, pairs, lag) for g, pairs in contrasts.items()}
        out[lag]["classes"] = [
            ["".join(np.array(m.vocab)[row == i]) for i in range(64)] for row in labels
        ]
        print(lag, flush=True)
    for a, b in [
        ("我愛你，", "你愛我，"),
        ("我愛你，", "我想你，"),
        ("我愛你，", "我愛她，"),
        ("風和雨，", "雨和風，"),
        ("春風來，", "秋風來，"),
    ]:

        def append(text):
            suffix = torch.tensor([m.id[c] for c in text]).repeat(len(ctx), 1)
            return torch.cat([ctx[:, :12], suffix], 1)

        out[a + " → " + b] = contrast(m, append(a), append(b))
    Path("probes.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    np.save("build/classes.npy", maps)
    ids = torch.cat([draw(m, 8060, 96), draw(m, 8061, 96), balanced(8062, 48)])
    seen = set()
    for name in ("fit", "select", "test", "stress", "fresh", "shuffled"):
        seen.update(map(tuple, np.load(f"build/{name}.npz")["ids"].tolist()))
    rows = set(map(tuple, ids.tolist()))
    assert len(rows) == len(ids) and not rows.intersection(seen)
    ref = torch.cat([m.forward(t).exp() for t in ids.split(24)])
    np.savez("build/probe.npz", ids=ids.numpy(), ref=ref.numpy())


if __name__ == "__main__":
    main()
