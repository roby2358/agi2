"""Fit directional removal on three calibration transitions, then close the loop."""

import json
from pathlib import Path
import torch
from review_sets import load, reviews
from hard_positions import behavior, paired
from dynamics import nearest, metrics

DEPTH = (1, 2, 3, 4, 8, 16, 32)


def rms(x):
    return x.square().mean(-1, keepdim=True).sqrt()


def removal(states, write):
    basis = torch.linalg.eigh(write.T @ write)[1]
    numerator = ((states[2] @ basis) * (write @ basis)).sum(0)
    denom = sum((x @ basis).square().sum(0) for x in states)
    rates = (numerator / denom.clamp_min(1e-15)).clamp(0, 1)
    uniform = (numerator.sum() / denom.sum()).clamp(0, 1)
    return basis, rates, uniform


def policies(model, ids):
    x = model.w["embed"][ids]
    states = [x]
    for _ in range(3):
        states.append(model.block(states[-1]))
    a, b, c, d = [y.flatten(0, 1) for y in states]
    basis, rates, uniform = removal((a, b, c), d - c)
    rng = torch.Generator().manual_seed(92003)
    q = torch.linalg.qr(torch.randn(128, 128, dtype=x.dtype, generator=rng)).Q
    ceiling = torch.quantile(rms(c), 0.95)
    selective = (basis * rates) @ basis.T
    random = (q * rates) @ q.T
    return dict(
        unchanged=lambda x, y: y,
        selective=lambda x, y: y - x @ selective,
        uniform=lambda x, y: y - uniform * x,
        random=lambda x, y: y - x @ random,
        ceiling=lambda x, y: y * (ceiling / rms(y).clamp_min(1e-15)).clamp_max(1),
    ), dict(ceiling=float(ceiling), uniform=float(uniform), rates=rates.tolist())


def run(model, ids, ref, masks, methods):
    rows = {}
    keep = {}
    for name, step in methods.items():
        x = model.w["embed"][ids]
        rows[name] = {}
        for n in range(1, 33):
            y = step(x, model.block(x))
            if n in DEPTH:
                p = model.decode(ids, y)
                if not torch.isfinite(p).all():
                    raise ValueError("Nonfinite probabilities")
                if n == 2 and name == "unchanged":
                    torch.testing.assert_close(p, model(ids))
                row = behavior(p, ref, masks)
                row.update(
                    rms=float(y.square().mean().sqrt()),
                    step=float((y - x).norm() / x.norm()),
                )
                rows[name][n] = row
                if n in (2, 16):
                    keep[name, n] = p
            x = y
        print(
            name,
            *[round(rows[name][k]["all"]["top"] * 100, 2) for k in DEPTH],
            flush=True,
        )
    for name in methods:
        for n in (2, 16):
            for key in ("all", "miss"):
                rows[name][n][key]["selective_gain"] = paired(
                    keep["selective", n], keep[name, n], ref, masks[key]
                )
    return dict(counts={k: int(v.sum()) for k, v in masks.items()}, arms=rows)


def diagnostics(model, methods, ids, vocab):
    start = model.w["embed"]
    initial = nearest(start)
    draws = torch.rand(
        32,
        len(ids),
        384,
        dtype=start.dtype,
        generator=torch.Generator().manual_seed(92004),
    )
    noise = -(-draws.log()).log()
    out = {}
    for name in ("unchanged", "selective", "uniform"):
        step = methods[name]
        x = start.unsqueeze(1)
        rows = {}
        for n in range(1, 33):
            x = step(x, model.block(x))
            if n in DEPTH:
                rows[n] = dict(
                    retained=float((nearest(x[:, 0]) == initial).double().mean())
                )
        for n in (2, 16, 32):
            prefix = ids
            for draw in noise:
                x = model.w["embed"][prefix]
                for _ in range(n):
                    x = step(x, model.block(x))
                score = model.decode(prefix, x)[:, -1].log() / 0.85 + draw
                score[:, 1] = -torch.inf
                prefix = torch.cat([prefix, score.argmax(1, keepdim=True)], 1)
            rows[n].update(metrics(prefix[:, ids.size(1) :], vocab))
        out[name] = rows
        print(name, "repetition", *[rows[n]["repeat"] for n in (2, 16, 32)], flush=True)
    return out


@torch.no_grad()
def main():
    model, m, train = load()
    methods, params = policies(model, train[:192])
    results = dict(params=params)
    for name, ids, ref, masks in reviews(m, train, 92000):
        if name == "poems":
            openings = ids[:16, :7]
        results[name] = run(model, ids, ref, masks, methods)
        Path("build/partial.json").write_text(json.dumps(results))
    results["diagnostics"] = diagnostics(model, methods, openings, m.vocab)
    Path("results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
