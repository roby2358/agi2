"""Roll different passage lengths or hold the initial call fixed."""

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from study import (
    E,
    encode,
    held,
    idf,
    model,
    normalize,
    pool_score,
    state,
    terms,
    tilt,
    word_map,
)

ROOT = Path(__file__).parent
ROWS = encode(held, terms)
NAMES = ("base", "16", "32", "64", "128", "256", "fixed", "dual")
SEEDS = (97, 110, 111, 112)


def direction(x, name, m, anchor):
    if name == "fixed":
        return anchor
    width = int(name) if name.isdigit() else 16
    r = normalize(state(x[-width - 4 : -4]) @ m)
    return (r + anchor) / 2 if name == "dual" else r


def forecast(x, name, m, anchor):
    p = model.predict(x)
    if name == "base":
        return p
    seen = np.zeros(len(p), bool)
    seen[x[-257:]] = True
    return tilt(p, seen, direction(x, name, m, anchor), 0.2)


def generate(prompt, name, m, seed):
    x = list(prompt)
    anchor = normalize(state(prompt[:16]) @ m)
    rng = np.random.default_rng(seed)
    for _ in range(320):
        p = forecast(x, name, m, anchor)
        p[x[-8:]] *= 0.5
        top = np.argsort(-p, kind="stable")[:32]
        x.append(int(rng.choice(top, p=p[top] / p[top].sum())))
    return np.array(x[20:])


def evaluate(name, shared=False, runner=None, teacher=None):
    width = int(name) if name.isdigit() else 16
    m = None if teacher and runner else word_map(width=16 if shared else width)
    if (teacher is None) != (runner is None):
        raise ValueError("Provide both evaluation callbacks or neither")
    if runner is None:
        runner = lambda prompt, seed: generate(prompt, name, m, seed)
    score = pool_score(E, idf)
    pairs = []
    losses = []
    examples = []
    for i, row in enumerate(ROWS):
        if len(row) < 80:
            continue
        anchor = None if teacher else normalize(state(row[:16]) @ m)
        loss = (
            teacher(row)
            if teacher
            else [
                -np.log2(forecast(row[:j], name, m, anchor)[row[j]])
                for j in range(260, len(row))
                if row[j]
            ]
        )
        if loss:
            losses.append([i, len(loss), float(sum(loss))])
        a, b = row[:20], row[-20:]
        seen = np.r_[a, b]
        for seed in SEEDS:
            y, w = [runner(x, seed) for x in (a, b)]
            if seed == 97 and len(examples) < 4:
                for prompt, answer in [(a, y), (b, w)]:
                    examples.append([" ".join(terms[prompt]), " ".join(terms[answer])])
            values = []
            for start, end in [
                (0, 16),
                (16, 32),
                (32, 64),
                (64, 128),
                (128, 192),
                (192, 256),
                (256, 320),
            ]:
                u, v = [z[start:end] for z in (y, w)]
                u, v = [z[~np.isin(z, seen)] for z in (u, v)]
                margin = score(a, u) + score(b, v) - score(a, v) - score(b, u)
                values.append(float(margin))
            rep = np.mean([1 - len(set(zip(z, z[1:]))) / 319 for z in (y, w)])
            pairs.append([i, seed, float(rep), *values])
    print(name, "finished", flush=True)
    return dict(losses=losses, pairs=pairs, examples=examples)


def summarize(raw, reference="16"):
    def wins(data):
        x = np.array(data["pairs"])[:, 3:]
        return (x > 1e-10) + 0.5 * (abs(x) <= 1e-10)

    ref = wins(raw[reference])[:, -1]
    result = {}
    for name, data in raw.items():
        w = wins(data)
        losses = np.array(data["losses"])
        d = (w[:, -1] - ref).reshape(-1, len(SEEDS)).mean(1)
        boot = np.random.default_rng(110).choice(d, (10000, len(d))).mean(1)
        result[name] = dict(
            bits=round(float(losses[:, 2].sum() / losses[:, 1].sum()), 5),
            tokens=int(losses[:, 1].sum()),
            poems=len(losses),
            wins=w.sum(0).tolist(),
            repeat=round(float(np.mean(np.array(data["pairs"])[:, 2])), 5),
            late_vs_16=np.percentile(boot, [2.5, 97.5]).round(4).tolist(),
        )
    return result


if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool:
        raw = dict(zip(NAMES, pool.map(evaluate, NAMES)))
    results = summarize(raw)
    for file, obj in [("paired", raw), ("results", results)]:
        (ROOT / (file + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    print(results)
