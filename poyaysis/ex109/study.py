"""Fit frozen-width language heads and score the deployed readout."""

import json
import sys
from pathlib import Path

import numpy as np

from compiler import RANK, counts, encode, forecast, split
from experiments.analogy.study import Study, probe_details
from model import cases

from .data import BUILD, ROOT, load, prepare
from .writer import local, scatter

TRIALS = [ROOT, *(ROOT / f"ex109{letter}" for letter in "abcdefghij")]
PLANS = [json.loads((folder / "plan.json").read_text()) for folder in TRIALS]


def uniform_long(rows, n):
    matrix = np.zeros((n, n))
    for row in rows:
        window = np.lib.stride_tricks.sliding_window_view(np.pad(row, (64, 0)), 65)
        x, y = window[:, :64], window[:, 64]
        mask = (x != 0) & (y[:, None] != 0)
        np.add.at(matrix, (x, y[:, None]), mask / mask.sum(1, keepdims=True).clip(1))
    return matrix


def local_control(spec, n):
    with np.load(BUILD / "reference.npz") as data:
        ref = dict(data)
    src, y, mask, f = local(ref)
    if spec == "frame_lag":
        weights = f[:, :, 0] * mask
        weights[~ref["supported"], 1:] = 0
        weights /= weights.sum(1, keepdims=True).clip(1e-12)
        return scatter(src, y, weights, n)
    keep = ref["shift"].sum(1) > 0
    if spec == "eligible":
        weights = mask * keep[:, None] / mask.sum(1, keepdims=True).clip(1)
    else:
        weights = f[:, :, 2] * mask
        weights *= keep[:, None] / weights.sum(1, keepdims=True).clip(1e-12)
        if spec == "scrambled":
            rng = np.random.default_rng(97)
            for i in np.flatnonzero(keep):
                weights[i, mask[i]] = rng.permutation(weights[i, mask[i]])
    return scatter(src, y, weights, n)


def stored(name):
    return np.load(BUILD / f"{name}.npy")


def evidence(spec, rows, n):
    if spec.startswith("mass"):
        i = spec[-1]
        c = stored("write" + i)
        return c * (stored("band" + i).sum() / c.sum())
    if spec == "uniform64":
        return uniform_long(rows, n)
    if spec == "mixed64":
        return (uniform_long(rows, n) + stored("write3")) / 2
    if spec in {"frame_lag", "supported", "scrambled", "eligible"}:
        return local_control(spec, n)
    return stored(spec)


def factors(spec, rows, n):
    cache = BUILD / "factors"
    cache.mkdir(exist_ok=True)
    path = cache / f"{spec}.npy"
    if path.exists():
        return np.load(path)
    table = evidence(spec, rows, n)
    expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
    s = np.log((table / expected.clip(1e-12)).clip(1)) * table / (table + 5) / 0.35
    s -= s.mean(1, keepdims=True)
    eig, u = np.linalg.eigh(s @ s.T)
    root = eig[-RANK:].clip(1e-12) ** 0.25
    left = u[:, -RANK:]
    block = np.column_stack([left * root, (s.T @ left) / root]) * RANK**0.25
    np.save(path, block)
    return block


def compile_plan(bank, rows, plan):
    m = np.column_stack([factors(spec, rows, len(bank["terms"])) for spec in plan])
    _, axes = np.linalg.eigh(m.T @ m)
    w = axes[:, -256:]
    e = m @ w
    lag = np.array(
        [forecast(e, counts(rows, len(e), k), bank["prior"]) for k in range(1, 5)]
    )
    return dict(bank, embedding=e, bands=w.T, lag=lag)


def score(bank, poems, stride):
    study = Study(bank)
    res, detail = probe_details(study, [0])
    metrics = res[0]
    metrics["signal9"] = sum(d["signal_wins"] for d in detail)
    totals = np.zeros(5)
    n = fresh = 0
    for i, (x, y) in enumerate(cases(encode(poems, bank["terms"]))):
        if i % stride:
            continue
        p = study.model.predict(x)
        loss = -np.log2(p[y])
        totals[0] += loss
        totals[1] += p.argmax() == y
        n += 1
        if y not in x:
            fresh += 1
            totals[2] += loss + np.log2(1 - p[np.unique(x)].sum())
            totals[3] += (p > p[y]).sum() < 32
            totals[4] += loss
    stats = totals / [n, n, fresh, fresh, fresh]
    metrics.update(zip(("bits", "top1", "conditional", "access", "fresh_bits"), stats))
    metrics.update(n=n, fresh=fresh)
    print(stats.round(5), metrics["wins"], metrics["signal9"], flush=True)
    return metrics


def run(path, mode):
    if mode == "prepare":
        prepare(path)
        return
    bank, rows, held = load(path)
    assert (BUILD / "digest").read_text() == str(bank["digest"])
    dev = split(path)[0][: len(held)]
    if mode == "held":
        result = {"original": score(bank, held, 1)}
        for i, plan in enumerate(PLANS):
            with np.load(BUILD / f"{i}.npz") as weights:
                candidate = dict(weights)
            result[str(i)] = score(candidate, held, 1)
        name = "held"
    elif mode == "original":
        result = score(bank, dev, 4)
        name = mode
    else:
        i = int(mode)
        if not 0 <= i < len(TRIALS):
            raise ValueError("Trial must be in 0..10")
        candidate = compile_plan(bank, rows, PLANS[i])
        np.savez(BUILD / f"{i}.npz", **candidate)
        result = {"plan": PLANS[i], "metrics": score(candidate, dev, 4)}
        name = TRIALS[i] / "results"
    (ROOT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
