"""Discover a nonlinear block, fit readouts, and compare on fresh TinyStories."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import resource
import sys
import time
from collections import Counter

import numpy as np
from block import (
    BASE,
    HERE,
    PROMPTS,
    attention,
    base,
    compile_ff,
    features,
    generate,
    load,
    nonlinear,
    norm,
    trace,
)
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(HERE.parent))
from ex59.discover import clusters, registry
from ex59.model import forward


def sample(tok, ref, extra=0):
    rows = json.loads((HERE.parents[1] / "samples/data00.json").read_bytes())
    unique = {r["story"]: i for i, r in enumerate(rows) if r["story"].strip()}
    rng = np.random.default_rng(59)
    first = rng.choice(list(unique.values()), 500, replace=False)
    used = set(first)
    ids = np.r_[
        first,
        rng.permutation([i for i in unique.values() if i not in used])[: 4600 + extra],
    ]
    stories = [np.array(tok.encode(rows[i]["story"]).ids) for i in ids]
    train = stories[:5000]
    assert len(set(ids)) == 5100 + extra and sum(map(len, train)) == ref["tokens"]
    assert tok.encode(PROMPTS[0]).ids == ref["trace"]["prompt_ids"]
    windows = np.random.default_rng(590)
    check = {int(k): set(v) for k, v in ref["examples"].items()}
    for i, s in enumerate(train):
        for q, chunk in enumerate(np.array_split(np.arange(len(s)), 4)):
            j = int(windows.integers(chunk[0], chunk[-1] - 14))
            for key in (8 * i + 2 * q, 8 * i + 2 * q + 1):
                if key in check:
                    assert tok.decode(s[j : j + 16].tolist()) in check[key]
    return train, stories[5000:], ids


def discover(stream, stories, ids, tok):
    ranges = np.split(np.arange(len(stream)), np.cumsum(list(map(len, stories)))[:-1])
    meta, bases, c = registry(ranges, stream)
    stats, groups, scores = clusters(c, meta, np.arange(len(meta)))
    selected = []
    sources = []
    projectors = {}
    for g in groups:
        i = g["rep"]
        m = meta[i]
        for col, v in enumerate(bases[i].T):
            if selected and np.max(abs(np.array(selected) @ v)) >= 0.99:
                continue
            selected.append(v)
            p = bases[i] @ bases[i].T
            projectors[i] = p.ravel() / np.sqrt(m["rank"])
            j = m["offset"]
            sources.append(
                dict(
                    **m,
                    candidate=i,
                    column=col,
                    strength=float(scores[i]),
                    support=g["support"],
                    stories=g["stories"],
                    row=int(ids[m["story"]]),
                    text=tok.decode(stories[m["story"]][j : j + 16].tolist()),
                )
            )
            if len(selected) == 128:
                break
        if len(selected) == 128:
            break
    info = {
        "candidates": len(meta),
        "ranks": dict(Counter(m["rank"] for m in meta)),
        "median_error": float(np.median([m["error"] for m in meta])),
        "clustering": stats["0.9"],
        "directions": len(selected),
        "sources": sources,
    }
    return np.stack(selected, axis=1), np.stack(list(projectors.values())), info


def chunks(stories, x, u):
    for start in range(0, len(stories), 32):
        batch = stories[start : start + 32]
        pairs = [attention(x, u, s) for s in batch]
        a, h, delta = [np.vstack([z[:-1] for z in col]) for col in zip(*pairs)]
        yield a, h, delta, np.concatenate([s[1:] for s in batch])


def fit(stories, x, u, params):
    gram = {}
    rhs = {}
    count = 0
    for a, h, _, t in chunks(stories, x, u):
        count += len(t)
        for n, y in features(a, h, params):
            if n not in gram:
                gram[n] = np.eye(y.shape[1])
                rhs[n] = np.zeros((len(x), y.shape[1]))
            gram[n] += y.T @ y
            np.add.at(rhs[n], t, y)
    return {n: np.linalg.solve(g, rhs[n].T) for n, g in gram.items()}, count


def evaluate(stories, model):
    _, x, u, params, read = model
    totals = {n: np.zeros(2, dtype=int) for n in read}
    norms = {n: 0.0 for n in ("token", "attention", "residual", *params)}
    rates = {n: np.zeros(256) for n in params}
    count = 0
    paired = Counter()
    for s in stories:
        winners = {}
        a, h, delta = attention(x, u, s[:-1])
        t = s[1:]
        count += len(t)
        for n, z in [("token", x[s[:-1]]), ("attention", delta), ("residual", h)]:
            norms[n] += np.linalg.norm(z, axis=1).sum()
        for n in read:
            if n in params:
                y, hid, d = nonlinear(h, params[n])
                if n == "D":
                    discovered_hidden = hid
                rates[n] += (hid > 0).sum(0)
                norms[n] += np.linalg.norm(d, axis=1).sum()
            else:
                y = a if n == "A" else h
            scores = y @ read[n]
            top = np.argpartition(scores, -5, axis=1)[:, -5:]
            winners[n] = scores.argmax(1)
            totals[n] += [
                (winners[n] == t).sum(),
                (top == t[:, None]).any(1).sum(),
            ]
        b, d = winners["B"], winners["D"]
        paired["changed"] += int((b != d).sum())
        paired["gained"] += int(((b != t) & (d == t)).sum())
        paired["lost"] += int(((b == t) & (d != t)).sum())
        active = (discovered_hidden > 0).sum(1)
        paired["none_active"] += int((active == 0).sum())
        paired["all_active"] += int((active == params["D"][2]).sum())
    return {
        "D_vs_B": dict(paired),
        "positions": count,
        "correct": {n: v.tolist() for n, v in totals.items()},
        "mean_norms": {n: float(v / count) for n, v in norms.items()},
        "active_pairs": {n: float(v.sum() / count) for n, v in rates.items()},
        "unit_rates": {n: (v / count).tolist() for n, v in rates.items()},
    }


def run():
    start = time.monotonic()
    times = {}

    def mark(name):
        times[name] = round(time.monotonic() - start, 3)
        print(name, times[name], flush=True)

    tok, x, u, old = base()
    ref = json.loads((BASE / "results.json").read_text())
    train, test, ids = sample(tok, ref)
    sample_ids = train[:500]
    s = train[0][:48]
    a, h, delta = attention(x, u, s)
    lifted = forward(x, u[:, :, None], s).reshape(len(s), 12, 64)
    assert np.allclose(a[:, :, None] * u.T, lifted)
    assert np.allclose(delta, lifted.mean(1))
    mark("sample")
    stream = np.vstack([attention(x, u, s)[1] for s in sample_ids])
    v, p, info = discover(stream, sample_ids, ids, tok)
    control = norm(x[np.concatenate(sample_ids)])
    _, q, ctrl = discover(control, sample_ids, ids, tok)
    similarity = p @ q.T
    i, j = linear_sum_assignment(-similarity)
    matches = similarity[i, j]
    info["closest_control_cosine"] = similarity.max(1).tolist()
    mark("discovery")
    params = {}
    for seed in [60, 61, 62]:
        random = np.random.default_rng(seed).normal(size=v.shape)
        params[f"C{seed}"] = compile_ff(random / np.linalg.norm(random, axis=0), stream)
    params["D"] = compile_ff(v, stream)
    w, b, k = params["D"]
    z = h @ v
    expected = (np.sign(z) * np.maximum(abs(z) + b[:k], 0)) @ v.T / k
    assert np.allclose(nonlinear(h, params["D"])[2], expected)
    assert np.allclose(nonlinear(h, (w, b * 0, k))[2], z @ v.T / k)
    read, count = fit(train, x, u, params)
    assert count == ref["fit_transitions"]
    err = float(abs(read["A"] - old).max())
    print("baseline readout error", err, flush=True)
    assert err < 1e-7
    mark("readouts")
    weights = dict(read)
    for n, par in params.items():
        weights.update({n + key: value for key, value in zip("wbk", par)})
    np.savez_compressed(HERE / "block.npz", **weights)
    loaded = load()
    before = tok, x, u, params, read
    generations = {
        n: [generate(loaded, n, p, penalty=1) for p in PROMPTS] for n in read
    }
    assert generations["A"] == ref["generation"]
    for n in read:
        assert generations[n] == [generate(before, n, p, penalty=1) for p in PROMPTS]
    prefix = attention(x, u, s[:24])
    for (name, y), (_, yp) in zip(
        features(a, h, params), features(*prefix[:2], params)
    ):
        assert np.allclose(y[:24] @ read[name], yp @ read[name])
    metrics = evaluate(test, loaded)
    print(metrics["correct"], metrics["positions"], flush=True)
    mark("verified_and_evaluated")
    result = {
        "discovery": info,
        "control": ctrl,
        "matched_cosines": matches.tolist(),
        "evaluation": metrics,
        "train_transitions": count,
        "discovery_tokens": len(stream),
        "baseline_error": err,
        "held_out_rows": ids[5000:].tolist(),
        "generations": generations,
        "trace": trace(loaded, PROMPTS[2]),
        "cumulative_seconds": times,
        "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
