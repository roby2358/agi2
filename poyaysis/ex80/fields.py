"""Turn short character histories into score tables, then normalize over all competitors."""

import json
from pathlib import Path

import numpy as np

from compose import (
    Daughter,
    V,
    compose,
    context,
    decode,
    draw,
    first,
    fit,
    lookup,
    mean_table,
    observe,
    schedule,
    torch,
)
from evaluate import quality, ensemble
from bytecode80 import emit
from refine import trace


def shift(ids, d):
    if d == 0:
        return ids
    return np.pad(ids[:, :-d], ((0, 0), (d, 0)), constant_values=V)


def terms(ids, x):
    parts = []
    residual = x.copy()
    for d in range(3):
        token = shift(ids, d)
        part = mean_table(token, residual, V + 1)
        parts.append(part)
        residual -= part[token]
    return parts


def compile_scores(q, k):
    # Turn each inner product into a table before looking up any test examples.
    return [[(u[:, :64] @ v[:, :64].T, u[:, 64:] @ v[:, 64:].T) for v in k] for u in q]


def scores(q, k, ids, position):
    tables = compile_scores(q, k)
    out = np.broadcast_to(position, (len(ids), *position.shape)).copy()
    for i, row in enumerate(tables):
        a = shift(ids, i)[:, :, None]
        for j, (left, right) in enumerate(row):
            out += right[a, shift(ids, j)[:, None, :]]
            out[:, :, 1:] += left[a, shift(ids, j)[:, None, :-1]]
    return out


def normalize(s):
    i, j = np.triu_indices(s.shape[1], 1)
    s[:, i, j] = -np.inf
    w = np.exp(s - s.max(2, keepdims=True))
    return w / w.sum(2, keepdims=True)


def replay(m, h, train, x, ids, parts):
    name = f"layers.1.heads.{h}"

    def projected(role):
        return [u @ m.W[name + "." + role].numpy().T for u in parts]

    q = projected("q")
    k = [u / np.sqrt(128) for u in projected("k")]
    values = [u @ m.W[name + ".o"].numpy().T for u in projected("v")]
    position = m.W[f"position.{h}"].numpy()[:64, :64]
    a, v = observe(m, x, h)
    table, rules = fit(train, a, v)
    emit(h, table, rules)
    with open(f"build/fields{h}", "wb") as f:
        values[2].astype("<f8").tofile(f)
        np.array(compile_scores(q, k), dtype="<f8").tofile(f)
    fitted = lookup(ids, table)
    old = schedule(ids, rules, "full")[0]
    out = {"old": compose(fitted, old, 63)}
    expanded = fitted + values[2][shift(ids, 2)]
    out["value_only"] = compose(expanded, old, 63)
    for label, n, r in [
        ("shifted", 1, 1),
        ("query", 2, 1),
        ("key", 1, 2),
        ("both", 2, 2),
        ("two_each", 3, 3),
    ]:
        weights = normalize(scores(q[:n], k[:r], ids, position))
        out[label] = weights @ fitted
        if label == "two_each":
            out["expanded"] = weights @ expanded
    return out


def main():
    m = Daughter.load("../ex76")
    train = torch.tensor(np.load("build/fit.npz")["ids"])
    x = context(m, train)
    parts = terms(train.numpy(), x.numpy())
    ids = torch.cat([draw(m, 8100 + i, 96) for i in range(2)])
    assert not set(map(tuple, ids.tolist())).intersection(map(tuple, train.tolist()))
    l, b = [replay(m, h, train.numpy(), x, ids.numpy(), parts) for h in range(2)]
    ref = m.forward(ids).exp().numpy().reshape(-1, V)
    truth = [a @ v for a, v in [observe(m, context(m, ids), h) for h in range(2)]]
    x = first(m, ids)
    out = {}
    for key in l:
        p = decode(m, ids, x + torch.from_numpy(l[key] + b[key])).numpy().reshape(-1, V)
        if key == "old":
            base = (p.argmax(1) == ref.argmax(1)).astype(int)
        row = out[key] = quality(p, ref, base)
        row["head_error_ratio"] = [
            float(np.square(y[key] - t).sum() / np.square(y["old"] - t).sum())
            for y, t in zip([l, b], truth)
        ]
        print(key, row, flush=True)
    baseline = {}
    results = {}
    for mode, name in [(0, "original"), (6, "byte"), (8, "expanded")]:
        d = trace(ids.numpy(), [256, 1, 1, 15, 0, mode])
        for kind, pred in [("raw", d[2]), ("forest", ensemble("vote", d + (None,)))]:
            if mode == 0:
                baseline[kind] = (pred.argmax(1) == ref.argmax(1)).astype(int)
            results[name + "_" + kind] = quality(pred, ref, baseline[kind])
            print(name, kind, results[name + "_" + kind]["agreement"], flush=True)
    channels = trace(ids.numpy(), [256, 1, 1, 15, 0, 9])[1][:, 130:].reshape(
        len(ids), 64, 4, 128
    )
    for h, arm in enumerate([l, b]):
        np.testing.assert_allclose(
            channels[:, :, 2 + h], arm["expanded"], atol=1e-12, rtol=0
        )
    out["c"] = results
    Path("fields.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
