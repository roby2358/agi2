"""Descriptor interventions with ex80's original paired stimuli."""

import json
from pathlib import Path

import numpy as np
from themes import Daughter, PAIRS, CUE, READ, rms_norm, stimuli, torch, update
from prepare import draw

ROOT = Path(__file__).resolve().parent
THEMES = [s for pair in PAIRS for s in pair]
WRITES = ["L0H0", "L0H1", "FF0", "L1H0", "L1H1", "FF1"]


def paths(m, d):
    return tuple(
        (m.W[name + ".word"] + m.W[name + ".meaning"] @ d).T
        for name in ("input", "output")
    )


def midpoint(x):
    return x.reshape(-1, 2, *x.shape[1:]).mean(1).repeat_interleave(2, dim=0)


def trace(m, x, patch):
    """Replace a paired write everywhere. Recompute all downstream operations."""
    for layer in range(2):
        h = rms_norm(x)
        writes = [update(m, h, layer, i) for i in range(2)]
        x = x + sum(
            midpoint(u) if patch == f"L{layer}H{i}" else u for i, u in enumerate(writes)
        )
        w = m.W
        u = (rms_norm(x) @ w[f"layers.{layer}.first"].T).relu() @ w[
            f"layers.{layer}.second"
        ].T
        x = x + (midpoint(u) if patch == f"FF{layer}" else u)
    return rms_norm(x)


def difference(z):
    gap = z[..., :3].logsumexp(-1) - z[..., 3:].logsumexp(-1)
    return gap[::2] - gap[1::2]


def measure(m, ids, pair, variants):
    target = m.encode(pair[0][1:] + pair[1][1:])
    bias = m.W["bias"][READ][:, target]
    effects = {}
    cache = {}
    for name, (embed, output, patch) in variants.items():
        key = (id(embed), patch)
        if key not in cache:
            cache[key] = trace(m, embed[ids], patch)[:, READ]
        z = cache[key] @ output[target].T + bias
        effects[name] = difference(z).reshape(-1, 2, 3).mean(-1).numpy()
    return effects


def summarize(values):
    avg = np.mean(values, axis=0)
    rng = np.random.default_rng(8001)
    draws = avg[rng.integers(len(avg), size=(2000, len(avg)))].mean(1)
    return dict(
        mean=avg.mean(0).tolist(),
        ci=np.quantile(draws, [0.025, 0.975], axis=0).tolist(),
        pairs=np.mean(values, axis=1).tolist(),
    )


def factorial(m, estimated):
    d = m.W["descriptors"]
    plain_in, plain_out = paths(m, torch.zeros_like(d))
    recovered = paths(m, estimated)
    variants = {
        "intact": (m.embed, m.unembed, None),
        "input_only": (m.embed, plain_out, None),
        "output_only": (plain_in, m.unembed, None),
        "neither": (plain_in, plain_out, None),
        "estimated": (*recovered, None),
    }
    test = m.encode("".join(THEMES))
    for label, change in [
        ("zero_targets", torch.zeros_like(d[:, test])),
        ("rotated", d[:, test].roll(4, 1)),
    ]:
        altered = d.clone()
        altered[:, test] = change
        variants[label] = (*paths(m, altered), None)
    for name in WRITES:
        variants[name] = (m.embed, m.unembed, name)
    base = stimuli(m, 384)[:, 0].copy()
    results = {}
    for pair in PAIRS:
        base[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        batches = [
            measure(m, torch.tensor(b.reshape(-1, 22)), pair, variants)
            for b in np.split(base, 6)
        ]
        for k in variants:
            results.setdefault(k, []).append(np.concatenate([b[k] for b in batches]))
    r = {k: np.stack(v) for k, v in results.items()}
    r["interaction"] = r["intact"] - r["input_only"] - r["output_only"] + r["neither"]
    for k in WRITES:
        r[k + "_loss"] = r["intact"] - r[k]
    return {k: summarize(v) for k, v in r.items()}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def geometry(m):
    d = m.W["descriptors"].T.numpy()
    ids = np.array(m.encode("".join(THEMES)))
    features = {}
    for i, row in enumerate(d.T):
        features[i] = "".join(np.array(m.vocab)[row > 0])
    (ROOT / "coordinates.json").write_text(
        json.dumps(features, ensure_ascii=False, indent=2) + "\n"
    )
    rng = np.random.default_rng(8002)
    order = np.stack([ids] + [rng.permutation(ids) for _ in range(2000)]).reshape(
        -1, 12, 4
    )
    out = {}
    for name, x in [
        ("descriptor", d),
        ("input", m.embed.numpy()),
        ("output", m.unembed.numpy()),
        ("identity_in", m.W["input.word"].T.numpy()),
        ("identity_out", m.W["output.word"].T.numpy()),
    ]:
        u = unit(x)
        i, j = np.triu_indices(4, 1)
        score = (u @ u.T)[order[:, :, i], order[:, :, j]].mean((1, 2))
        out[name] = [score[0], score[1:].mean(), np.quantile(score[1:], 0.975)]
    return out


def corpus(m):
    path = Path("build/fit.npz")
    if path.exists():
        with np.load(path) as data:
            return data["ids"]
    return torch.cat([draw(m, 8000 + i, 96) for i in range(8)]).numpy()


def recover(m):
    # Only anchors outside the twelve groups supply descriptor labels.
    seq = corpus(m)
    d = m.W["descriptors"].T.numpy()
    count = np.zeros((len(d), len(d)))
    for lag in range(1, 9):
        np.add.at(count, (seq[:, :-lag], seq[:, lag:]), 1 / lag)
    count = np.concatenate([count, count.T], 1)
    x = unit(np.sqrt(count))
    test = m.encode("".join(THEMES))
    fit = np.setdiff1d(np.arange(len(d)), test)
    mu = d[fit].mean(0)
    kernel = x[fit] @ x[fit].T
    a = (x[test] @ x[fit].T) @ np.linalg.inv(kernel + np.eye(len(fit)))
    pred = mu + a @ (d[fit] - mu)
    rng = np.random.default_rng(8003)
    controls = [mu + a @ (d[rng.permutation(fit)] - mu) for _ in range(200)]

    def score(z):
        return (unit(z) * unit(d[test])).sum(1).mean()

    null = [score(z) for z in controls]
    metrics = dict(
        cosine=score(pred),
        shuffled=np.mean(null),
        shuffled95=np.quantile(null, 0.95),
        skill=1 - ((pred - d[test]) ** 2).sum() / ((d[test] - mu) ** 2).sum(),
        counts=np.bincount(seq.ravel(), minlength=len(d))[test].tolist(),
    )
    result = d.copy()
    result[test] = pred
    return torch.tensor(result.T), metrics


@torch.inference_mode()
def main():
    m = Daughter.load("../ex76")
    estimated, stats = recover(m)
    out = dict(pairs=PAIRS, geometry=geometry(m), recovery=stats)
    print(out, flush=True)
    out["effects"] = factorial(m, estimated)
    for name, report in out["effects"].items():
        print(name, report["mean"], flush=True)
    (ROOT / "results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
