"""Compile category rules and sparse corrections to first-layer attention."""

import json
from pathlib import Path

import numpy as np

from compose import V, decode
from data import balanced
from evaluate import quality
from intertwine import Daughter, draw, rms_norm, torch, update
from residuals import compile_rules, expand


def categories(m):
    groups = json.loads(Path("categories.json").read_text())
    assert sorted("".join(groups.values())) == sorted(m.vocab)
    labels = np.empty(V, int)
    for i, s in enumerate(groups.values()):
        labels[[m.id[c] for c in s]] = i
    return labels


def exact(m):
    h = rms_norm(m.embed)
    scores = []
    values = []
    for i in range(2):
        name = f"layers.0.heads.{i}."
        q, k, v, o = [m.W[name + s].T for s in "qkvo"]
        a, b = h @ q, h @ k
        scores.extend(
            [
                (a[:, s] @ b[:, s].T).numpy() / np.sqrt(128)
                for s in (slice(64), slice(64, None))
            ]
        )
        values.append((h @ v @ o).numpy())
    return np.stack(scores), np.stack(values)


def frequency(ids):
    # Counts of causal query/key pairs for both score components.
    tri = np.tril_indices(ids.shape[1])
    counts = []
    for offset in (1, 0):
        t, j = [x[tri[1] >= offset] for x in tri]
        pair = ids[:, t] * V + ids[:, j - offset]
        counts.append(np.bincount(pair.ravel(), minlength=V * V).reshape(V, V))
    return np.tile(counts, (2, 1, 1)), np.bincount(ids.ravel(), minlength=V)


def means(x, indices):
    _, inv, n = np.unique(indices.ravel(), return_inverse=True, return_counts=True)
    rows = x.reshape(len(inv), -1)
    table = np.zeros((len(n), rows.shape[1]))
    np.add.at(table, inv, rows)
    table /= n[:, None]
    return table[inv].reshape(x.shape), len(n)


def abstract(truth, labels):
    s, v = truth
    pair = labels[:, None] * V + labels[None, :] + np.eye(V, dtype=int) * V * V
    a, n = means(s.transpose(1, 2, 0), pair)
    b, k = means(v.transpose(1, 0, 2), labels)
    return (a.transpose(2, 0, 1), b.transpose(1, 0, 2)), (n, k)


def order(truth, base, counts):
    ds, dv = [(t - b) ** 2 for t, b in zip(truth, base)]
    return [
        np.argsort(-loss.ravel(), kind="stable")
        for loss in ((counts[0] * ds).sum(0), counts[1] * dv.sum((0, 2)))
    ]


def restore(truth, base, ranking, budget):
    s, v = [x.copy() for x in base]
    i, j = np.unravel_index(ranking[0][: budget[0]], (V, V))
    k = ranking[1][: budget[1]]
    s[:, i, j] = truth[0][:, i, j]
    v[:, k] = truth[1][:, k]
    return s, v


def first_lookup(m, ids, tables):
    s, v = map(torch.from_numpy, tables)
    x = m.embed[ids]
    for h in range(2):
        q = ids[:, :, None]
        scores = s[2 * h + 1][q, ids[:, None, :]]
        scores[:, :, 1:] += s[2 * h][q, ids[:, None, :-1]]
        scores += m.W[f"position.{h}"][:64, :64]
        scores.masked_fill_(torch.ones(64, 64, dtype=torch.bool).triu(1), -torch.inf)
        x = x + scores.softmax(-1) @ v[h][ids]
    x = x + (rms_norm(x) @ m.W["layers.0.first"].T).relu() @ m.W["layers.0.second"].T
    return x


def predict(m, ids, tables):
    x = first_lookup(m, ids, tables)
    h = rms_norm(x)
    return (
        decode(m, ids, x + update(m, h, 1, 0) + update(m, h, 1, 1))
        .numpy()
        .reshape(-1, V)
    )


def main():
    m = Daughter.load("../ex76")
    truth = exact(m)
    labels = categories(m)
    shuffled = labels.copy()
    shuffled[labels >= 6] = np.random.default_rng(8122).permutation(labels[labels >= 6])
    train = np.load("build/fit.npz")["ids"]
    counts = frequency(train)
    ids = torch.cat([draw(m, 8120, 96), draw(m, 8121, 96), balanced(8123, 48)])
    assert set(map(tuple, train.tolist())).isdisjoint(map(tuple, ids.tolist()))
    ref = m.forward(ids).exp().numpy().reshape(-1, V)
    np.testing.assert_allclose(predict(m, ids, truth), ref, atol=1e-12, rtol=0)
    rules, size = abstract(truth, labels)
    flat, small = abstract(truth, np.zeros(V, int))
    denom = [np.square(t - b).sum() for t, b in zip(truth, flat)]
    out = {"base_entries": size, "arms": {}}
    targets = {}
    for name, base, cost in [
        ("rules", rules, size),
        ("shuffled", *abstract(truth, shuffled)),
        ("flat", flat, small),
        ("uniform", rules, size),
    ]:
        ranking = order(
            truth,
            base,
            counts if name != "uniform" else tuple(np.ones_like(x) for x in counts),
        )
        arm = out["arms"][name] = {}
        for n, k in [
            (0, 0),
            (128, 4),
            (512, 16),
            (2048, 32),
            (8192, 64),
            (32768, 128),
            (65536, 256),
        ]:
            budget = (n + size[0] - cost[0], k + size[1] - cost[1])
            tables = restore(truth, base, ranking, budget)
            if name == "rules":
                program = compile_rules(labels, truth, base, ranking, budget)
                if n == 2048:
                    np.savez("build/residuals.npz", **program)
                    with np.load("build/residuals.npz") as disk:
                        program = dict(disk)
                    out["example"] = {
                        "pairs": [
                            m.decode(list(np.unravel_index(p, (V, V))))
                            for p in program["pairs"][:10]
                        ],
                        "characters": m.decode(program["characters"].tolist()),
                        "scalars": sum(
                            program[key].size
                            for key in (
                                "scores",
                                "values",
                                "score_delta",
                                "value_delta",
                            )
                        ),
                    }
                rebuilt = expand(program)
                for x, y in zip(rebuilt, tables):
                    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
                tables = rebuilt
            pred = predict(m, ids, tables)
            if name == "rules":
                targets[n] = (pred.argmax(1) == ref.argmax(1)).astype(int)
            cut = 192 * 64
            row = arm[n] = quality(pred[:cut], ref[:cut], targets[n][:cut])
            row["balanced"] = quality(pred[cut:], ref[cut:], targets[n][cut:])
            row["exceptions"] = budget
            row["table_gain"] = [
                float(1 - np.square(t - b).sum() / d)
                for t, b, d in zip(truth, tables, denom)
            ]
            print(name, budget, row["agreement"], row["table_gain"], flush=True)
    out["ablation"] = {}
    for key, tables in [
        ("flat_only", flat),
        ("exact_values", (rules[0], truth[1])),
        ("exact_scores", (truth[0], rules[1])),
    ]:
        pred = predict(m, ids, tables)
        out["ablation"][key] = quality(pred[:cut], ref[:cut], targets[0][:cut])
    Path("exceptions.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
