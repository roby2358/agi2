"""Reconstruct both second-layer heads by revealing one history entry at a time."""

import json
from pathlib import Path

import numpy as np

from bytecode80 import emit, evaluate
from data import balanced
from intertwine import Daughter, context, draw, rms_norm, torch, first

V = 384


def decode(m, ids, x):
    w = m.W
    x = x + (rms_norm(x) @ w["layers.1.first"].T).relu() @ w["layers.1.second"].T
    h = rms_norm(x)
    logits = h @ m.unembed.T + w["bias"][: ids.shape[1]]
    both = torch.cat([logits, m._scores(h, "pointer", 2)], -1).softmax(-1)
    return (
        both[:, :, :V]
        .clone()
        .scatter_add_(2, ids[:, None, :].expand(-1, ids.shape[1], -1), both[:, :, V:])
    )


def observe(m, x, h):
    name = f"layers.1.heads.{h}"
    w = m.W
    a = m._scores(x, name, h).softmax(-1)
    v = (x @ w[name + ".v"].T) @ w[name + ".o"].T
    return a.numpy(), v.numpy()


def gates(a):
    sums = np.cumsum(a[:, :, ::-1], axis=2)[:, :, ::-1]
    return np.divide(a, sums, out=np.zeros_like(a), where=sums > 0)


def mean_table(ids, values, n):
    out = np.zeros((n, values.shape[-1]))
    np.add.at(out, ids.ravel(), values.reshape(ids.size, -1))
    return out / np.maximum(1, np.bincount(ids.ravel(), minlength=n))[:, None]


def fit(ids, a, v):
    # Back off rare pairs to the current query, then to distance alone.
    base = mean_table(ids, v, V)
    prior = np.pad(ids[:, :-1], ((0, 0), (1, 0)), constant_values=V)
    pairs = ids * (V + 1) + prior
    keys, indices, counts = np.unique(pairs, return_inverse=True, return_counts=True)
    correction = (
        mean_table(indices, v - base[ids], len(keys)) * (counts / (counts + 3))[:, None]
    )
    values = (base, keys, correction)
    weights = gates(a)
    rules = []
    for lag in range(1, ids.shape[1]):
        query = ids[:, lag:].ravel()
        key = ids[:, :-lag].ravel()
        y = np.diagonal(weights, -lag, axis1=1, axis2=2).ravel()
        avg = y.mean()
        q = (np.bincount(query, y, minlength=V) + 8 * avg) / (
            np.bincount(query, minlength=V) + 8
        )
        k = (np.bincount(key, y - q[query], minlength=V)) / (
            np.bincount(key, minlength=V) + 8
        )
        residual = y - np.clip(q[query] + k[key], 0, 1)
        codes, inv, n = np.unique(
            query * V + key, return_inverse=True, return_counts=True
        )
        pair = np.bincount(inv, residual) / (n + 5)
        rules.append((avg, q, k, codes, pair))
    return values, rules


def find(keys, query):
    ix = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    return ix, keys[ix] == query


def lookup(ids, table):
    base, keys, correction = table
    prior = np.pad(ids[:, :-1], ((0, 0), (1, 0)), constant_values=V)
    ix, ok = find(keys, ids * (V + 1) + prior)
    return base[ids] + ok[:, :, None] * correction[ix]


def schedule(ids, rules, mode):
    a = np.zeros((*ids.shape, ids.shape[1]))
    hits = 0
    for lag, (avg, q, k, codes, pair) in enumerate(rules, 1):
        query = ids[:, lag:]
        key = ids[:, :-lag]
        ix, ok = find(codes, query * V + key)
        hits += ok.sum()
        g = np.clip(q[query] + k[key] + pair[ix] * ok, 0, 1)
        if mode == "distance":
            g = avg
        elif mode == "binary":
            g = g >= 0.5
        elif mode == "byte":
            g = np.round(g * 255) / 255
        t = np.arange(lag, ids.shape[1])
        a[:, t, t - lag] = g
    return a, float(hits / (len(ids) * ids.shape[1] * (ids.shape[1] - 1) / 2))


def compose(v, g, limit):
    y = v.copy()
    for lag in range(1, limit + 1):
        t = np.arange(lag, v.shape[1])
        y[:, lag:] += g[:, t, t - lag, None] * (v[:, :-lag] - y[:, lag:])
    return y


def reconstruct(m, train, train_x, ids, x, h):
    a, v = observe(m, train_x, h)
    table, rules = fit(train.numpy(), a, v)
    emit(h, table, rules)
    fitted = lookup(ids, table)
    learned, coverage = schedule(ids, rules, "full")
    dist, _ = schedule(ids, rules, "distance")
    exact, values = observe(m, rms_norm(x), h)
    truth = exact @ values
    np.testing.assert_allclose(compose(values, gates(exact), 63), truth, atol=1e-12)
    arms = {
        "zero": np.zeros_like(truth),
        "constant": np.broadcast_to((a @ v).mean((0, 1)), truth.shape),
        "start": fitted,
        "distance": compose(fitted, dist, 63),
        "unigram": compose(table[0][ids], learned, 63),
        "exact_values": compose(values, learned, 63),
        "exact_gates": compose(fitted, gates(exact), 63),
        "truth": truth,
    }
    for lag in [1, 3, 7, 15, 31, 63]:
        arms[str(lag)] = compose(fitted, learned, lag)
    for mode in ["binary", "byte"]:
        arms[mode] = compose(fitted, schedule(ids, rules, mode)[0], 63)
    return arms, coverage


def main():
    m = Daughter.load("../ex76")
    train = torch.tensor(np.load("build/fit.npz")["ids"])
    ids = torch.cat([draw(m, 8090, 96), draw(m, 8091, 96), balanced(8092, 48)])
    assert not set(map(tuple, train.tolist())).intersection(map(tuple, ids.tolist()))
    x = first(m, ids)
    out = {}
    train_x = context(m, train)
    local, broad = [reconstruct(m, train, train_x, ids.numpy(), x, h) for h in range(2)]
    print("coverage", local[1], flush=True)
    l, b = local[0], broad[0]
    from refine import trace

    channels = trace(ids.numpy(), [256, 1, 1, 15, 0, 7])[1][:, 130:].reshape(
        len(ids), 64, 4, 128
    )
    for h, arms in enumerate([l, b]):
        np.testing.assert_allclose(
            channels[:, :, 2 + h], arms["byte"], atol=1e-12, rtol=0
        )
    ref = m.forward(ids).exp()

    def score(u, v):
        p = decode(m, ids, x + torch.from_numpy(u + v))
        if u is l["truth"] and v is b["truth"]:
            torch.testing.assert_close(p, ref)
        result = {}
        for label, i in [("poems", slice(0, 192)), ("noise", slice(192, None))]:

            def gain(pred, arms):
                return float(
                    1
                    - ((pred[i] - arms["truth"][i]) ** 2).sum()
                    / ((arms["constant"][i] - arms["truth"][i]) ** 2).sum()
                )

            result[label] = {
                "local": gain(u, l),
                "broad": gain(v, b),
                "agreement": (p[i].argmax(-1) == ref[i].argmax(-1))
                .double()
                .mean()
                .item(),
                "tv": (p[i] - ref[i]).abs().sum(-1).mean().item() / 2,
            }
        return result

    for name in l:
        out[name] = score(l[name], b[name])
        print(name, out[name]["poems"], flush=True)
    out["only_local"] = score(l["63"], b["truth"])
    out["only_broad"] = score(l["truth"], b["63"])
    c = evaluate(ids.numpy(), ref.numpy().reshape(-1, V))
    Path("compose.json").write_text(
        json.dumps({"coverage": local[1], "arms": out, "c": c}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
