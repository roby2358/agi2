"""Approximate Daughter's copy scores with additive lookup rules on visible IDs."""

import json
from pathlib import Path

import numpy as np

from data import balanced
from evaluate import quality
from exceptions import first_lookup
from fields import compile_scores, shift, terms
from induction import Daughter, draw, probes, torch
from intertwine import first, rms_norm, update
from refine import trace
from residuals import expand

V = 384


def hidden(m, ids, combined):
    if combined:
        with np.load("build/discovered_frequency.npz") as p:
            return hidden_from_tables(m, ids, expand(p))
    x = first(m, ids)
    h = rms_norm(x)
    return finish(m, x + update(m, h, 1, 0) + update(m, h, 1, 1))


def hidden_from_tables(m, ids, tables):
    x = first_lookup(m, ids, tables)
    channels = trace(ids.numpy(), [256, 1, 1, 15, 0, 9])[1][:, 130:].reshape(
        len(ids), 64, 4, 128
    )
    x = x + torch.tensor(channels[:, :, 2] + channels[:, :, 3])
    return finish(m, x)


def finish(m, x):
    return rms_norm(
        x + (rms_norm(x) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T
    )


def combine(ids, logits, scores):
    n = ids.shape[1]
    both = torch.cat([logits, scores], 2).softmax(-1)
    copy = both[:, :, V:]
    return both[:, :, :V].clone().scatter_add_(
        2, ids[:, None, :].expand(-1, n, -1), copy
    ), copy


def features(ids, labels):
    t, j = np.tril_indices(ids.shape[1])
    q = ids[:, t]
    k = ids[:, j]
    prior = shift(ids, 1)[:, j]
    stride = int(labels.max()) + 2
    cat = np.r_[labels, stride - 1]
    match = q == prior
    same = cat[q] == cat[prior]
    history = match.astype(int)
    for d in (1, 2):
        history += (
            (shift(ids, d)[:, t] == shift(ids, d + 1)[:, j]) & (history == d) & (j > d)
        )
    return {
        "constant": 0 * q,
        "literal": match.astype(int),
        "category": same.astype(int),
        "class_pair": cat[q] * stride + cat[prior],
        "class_value": cat[q] * stride + cat[k],
        "context": history * 8 + 4 * (q == k) + 2 * (t == j) + (j == 0),
        "near": cat[shift(ids, 1)[:, t]] * stride + cat[shift(ids, 2)[:, j]],
        "query": q,
        "prior": prior,
        "candidate": k,
        "pair": q * (V + 1) + prior,
        "value": q * V + k,
        "transition": prior * V + k,
        "previous_pair": shift(ids, 1)[:, t] * (V + 1) + shift(ids, 2)[:, j],
        "previous_value": shift(ids, 1)[:, t] * V + k,
        "distance": (t - j) + 128 * history,
        "repeat": history * V + k,
        "cue": history * V + q,
        "before": shift(ids, 1)[:, t] * V + q,
        "after": shift(ids, 2)[:, j] * V + k,
    }


STAGES = {
    "constant": ["constant"],
    "literal": ["literal"],
    "category": ["category", "class_pair", "class_value"],
    "context": ["context", "near"],
    "identity": ["query", "prior", "candidate"],
    "exceptions": ["pair", "value", "transition"],
    "extended": [
        "distance",
        "repeat",
        "cue",
        "before",
        "previous_pair",
        "previous_value",
        "after",
    ],
}


def fit_rules(ids, labels, target):
    f = features(ids, labels)
    residual = target.copy()
    rules = {}
    for stage, keys in STAGES.items():
        for key in keys:
            idx = f[key].ravel()
            smooth = 8 if stage in ("exceptions", "extended") else 1
            size = (
                (V + 1) ** 2
                if stage in ("exceptions", "extended")
                else max(V + 1, (int(labels.max()) + 2) ** 2)
            )
            table = np.bincount(idx, residual.ravel(), minlength=size) / (
                np.bincount(idx, minlength=size) + smooth
            )
            residual -= table[f[key]]
            rules[key] = table
    return rules


def compile_pointer(m, ids, labels):
    h = hidden(m, ids, False)
    t, j = np.tril_indices(ids.shape[1])
    pos = m.W["position.2"]
    y = m._scores(h, "pointer", 2)[:, t, j] - pos[t, j]
    rules = fit_rules(ids.numpy(), labels, y.numpy())
    parts = terms(ids.numpy(), h.numpy())
    q = [x @ m.W["pointer.q"].numpy().T for x in parts]
    k = [x @ m.W["pointer.k"].numpy().T / np.sqrt(128) for x in parts]
    return rules, compile_scores(q, k)


def alternatives(m, ids, labels, program):
    rules, tables = program
    n = ids.shape[1]
    t, j = np.tril_indices(n)
    pos = m.W["position.2"][:n, :n].numpy()
    f = features(ids, labels)
    y = np.zeros((len(ids), n, n)) - np.inf
    y[:, t, j] = 0
    for stage, keys in STAGES.items():
        for key in keys:
            y[:, t, j] += rules[key][f[key]]
        if stage == "literal":
            yield "literal_flat", torch.tensor(y)
            votes = y.copy()
            votes[:, t, j] = np.where(f["literal"], y[:, t, j], -np.inf)
            yield "votes", torch.tensor(votes)
        yield stage, torch.tensor(y + pos)
    del f
    y[:, t, j] = pos[t, j]
    for d in range(3):
        for a in range(d + 1):
            for b in range(d + 1):
                if max(a, b) != d:
                    continue
                left, right = tables[a][b]
                q = shift(ids, a)[:, :, None]
                y += right[q, shift(ids, b)[:, None, :]]
                y[:, :, 1:] += left[q, shift(ids, b)[:, None, :-1]]
        yield f"projected{d}", torch.tensor(y)


def assess(p, copy, ref, refcopy, baseline):
    a = copy.sum(-1)
    b = refcopy.sum(-1)
    metrics = quality(p.flatten(0, 1).numpy(), ref.flatten(0, 1).numpy(), baseline)
    metrics.update(
        mass=a.mean().item(),
        mass_mae=(a - b).abs().mean().item(),
        copy_tv=((copy - refcopy).abs().sum(-1) + (a - b).abs()).mean().item() / 2,
    )
    if a.min() > 0:
        metrics.update(
            position=(copy.argmax(2) == refcopy.argmax(2))[:, 1:]
            .double()
            .mean()
            .item(),
            conditional_tv=(copy / a[:, :, None] - refcopy / b[:, :, None])
            .abs()
            .sum(-1)[:, 1:]
            .mean()
            .item()
            / 2,
        )
    return metrics


def evaluate(m, ids, labels, program, combined):
    h = hidden(m, ids, combined)
    z = h @ m.unembed.T + m.W["bias"][: ids.shape[1]]
    scores = m._scores(h, "pointer", 2)
    orig, copy = combine(ids, z, scores)
    ref = m.forward(ids).exp()
    if not combined:
        torch.testing.assert_close(orig, ref)
    baseline = (orig.argmax(2) == ref.argmax(2)).numpy().ravel().astype(int)
    out = {}

    def record(key, p, c):
        out[key] = assess(p, c, ref, copy, baseline)

    record("original", orig, copy)
    record("disabled", z.softmax(2), torch.zeros_like(copy))
    for name, s in alternatives(m, ids.numpy(), labels, program):
        p, c = combine(ids, z, s)
        record(name, p, c)
        if name in ("literal", "exceptions", "extended", "projected2"):
            matched = s + (
                scores.logsumexp(2, keepdim=True) - s.logsumexp(2, keepdim=True)
            )
            record(name + "_oracle_mass", *combine(ids, z, matched))
            exact = scores + (
                s.logsumexp(2, keepdim=True) - scores.logsumexp(2, keepdim=True)
            )
            record(name + "_oracle_positions", *combine(ids, z, exact))
    return out


def probe_scores(m, labels, program):
    ids = torch.cat(probes(m))
    h = hidden(m, ids, False)
    z = h @ m.unembed.T + m.W["bias"][: ids.shape[1]]
    scores = m._scores(h, "pointer", 2)
    row = torch.arange(len(ids))
    target = torch.where(row < len(ids) // 2, 5, 15)
    expected = ids[row, target]
    control = ids[row, 20 - target]

    def measure(p):
        a = p[row, -1, expected]
        b = p[row, -1, control]
        return {
            "preference": ((a > b).double() + 0.5 * (a == b)).mean().item(),
            "top1": (p[:, -1].argmax(1) == expected).double().mean().item(),
            "successor_mass": a.mean().item(),
        }

    results = {
        "original": measure(combine(ids, z, scores)[0]),
        "disabled": measure(z.softmax(-1)),
    }
    for name, s in alternatives(m, ids.numpy(), labels, program):
        results[name] = measure(combine(ids, z, s)[0])
    return results


def main():
    m = Daughter.load("../ex76")
    labels = np.load("build/discovered_frequency.npz")["labels"]
    train = torch.tensor(np.load("build/fit.npz")["ids"])
    program = compile_pointer(m, train, labels)
    print("literal", program[0]["literal"][:2], flush=True)
    ids = torch.cat([draw(m, 8160 + i, 96) for i in range(2)])
    assert set(map(tuple, train.tolist())).isdisjoint(map(tuple, ids.tolist()))
    out = {"literal": program[0]["literal"][:2].tolist()}
    out["probes"] = probe_scores(m, labels, program)
    for name, rows, combined in [
        ("exact", ids, False),
        ("combined", ids, True),
        ("balanced", balanced(8162, 48), True),
    ]:
        results = out[name] = evaluate(m, rows, labels, program, combined)
        print(
            name, {k: round(r["agreement"], 4) for k, r in results.items()}, flush=True
        )
    Path("pointer.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
