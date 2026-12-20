"""Discover, freeze and probe a stack, then replay it on scrambled stories."""

import os

os.environ.update(
    OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false"
)
import json
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("ex62", "ex60")]
from block import PROMPTS, attention, norm
from study import compare, data, discover, evaluate, fit, heads, moments, scores, select

DAMPED = "--damped" in sys.argv


def scale(d):
    return 1 / 8 if DAMPED and d else 1


def project(u):
    return np.array([np.outer(v, v).ravel() for v in u.T])


def match(a, b):
    c = a @ b.T
    i, j = linear_sum_assignment(-c)
    return c[i, j].tolist()


def forward(h, u, gain=1):
    return norm(h + gain * heads(h, u) @ u.T / 12)


def advance(stream, u, gain=1):
    return [forward(h, u, gain) for h in stream]


def stack(h, layers):
    for d, u in enumerate(layers):
        h = forward(h, u, scale(d))
    return h


def raw_generation(tok, x, layers, w, prompt):
    ids = tok.encode(prompt).ids
    for _ in range(24):
        h = stack(x[ids[-61:]], layers)
        ids.append(int(np.argmax(np.r_[1, h[-1]] @ w)))
    return tok.decode(ids)


def geometry(stream):
    h = np.vstack(stream)
    eig = np.linalg.eigvalsh(np.cov(h.T))
    p = eig[eig > 0] / eig.sum()
    return {
        "variance": float(eig.sum()),
        "effective_rank": float(np.exp(-p @ np.log(p))) if len(p) else 0,
    }


def control(args):
    seed, discovery_ids, embedding, tops, layers = args
    rng = np.random.default_rng(seed)
    shuffled = [rng.permutation(s) for s in discovery_ids]
    assert all(
        np.array_equal(np.sort(a), np.sort(b)) for a, b in zip(discovery_ids, shuffled)
    )
    stream = [embedding[s] for s in shuffled]
    rows = []
    for d, top in enumerate(tops):
        r, p, _, _ = discover(stream)
        r["matches"] = match(top, p)
        rows.append(r)
        if d < len(layers):
            stream = advance(stream, layers[d], scale(d))
    print("shuffle", seed, [r["repeated"] for r in rows], flush=True)
    return rows


def compile_stack(method, parts, x):
    streams = [[x[s] for s in group] for group in parts[:3]]
    info = []
    decoders = []
    directions = []
    reps = []
    for d in range(5):
        start = time.monotonic()
        row, top, pool, u = discover(streams[0])
        reps.append(top)
        row.update(geometry(streams[0]))
        h = np.vstack(streams[0])
        row["mean_energy_fraction"] = float(
            np.sum(h.mean(0) ** 2) / np.mean((h * h).sum(1))
        )
        row["eligible"] = len(pool)
        info.append(row)
        decoders.append(fit(moments(streams[1], parts[1], len(x))))
        print(method, d, row["repeated"], len(pool), row["effective_rank"], flush=True)
        if d == 4:
            break
        if len(pool) < 12:
            row["shortfall"] = True
            break
        train, val = (
            (None, None)
            if method == "structural"
            else [moments(streams[i], parts[i], len(x), u) for i in (1, 2)]
        )
        if train is None:
            pick = sorted(
                range(len(pool)),
                key=lambda i: (
                    -pool[i]["stories"],
                    -pool[i]["support"],
                    pool[i]["error"],
                    pool[i]["candidate"],
                ),
            )
            ids = []
            for i in pick:
                if all((u[:, i] @ u[:, j]) ** 2 < 0.9 for j in ids):
                    ids.append(i)
                if len(ids) == 12:
                    break
        else:
            selected = select(pool, u, train, val, [method])[method]
            ids = selected["ids"]
            row["selection"] = selected
        if len(ids) < 12:
            row["shortfall"] = True
            break
        row["sources"] = [pool[i] for i in ids]
        v = u[:, ids]
        if directions:
            row.update(
                previous=match(project(directions[-1]), project(v)),
                first=match(project(directions[0]), project(v)),
            )
        directions.append(v)
        row["compile_seconds"] = time.monotonic() - start
        start = time.monotonic()
        h = np.vstack(streams[0])
        delta = scale(d) * np.vstack([heads(a, v) for a in streams[0]]) @ v.T / 12
        row["relative_update"] = float(np.linalg.norm(delta) / np.linalg.norm(h))
        streams = [advance(s, v, scale(d)) for s in streams]
        row["forward_seconds"] = time.monotonic() - start
        s = parts[0][0]
        if d == 0:
            assert np.allclose(attention(x, v, s)[1], streams[0][0])
        assert np.allclose(stack(x[s[:30]], directions), streams[0][0][:30])
        assert np.allclose(
            stack(x[s[-(1 + 15 * len(directions)) :]], directions)[-1],
            streams[0][0][-1],
        )
    return info, directions, decoders, reps


def run():
    start = time.monotonic()
    tok, x, parts, ids = data(1200 if DAMPED else 600)
    prev = json.loads((HERE.parent / "ex62/splits.json").read_text())
    assert not (
        set(ids["selection"] + ids["test"]) & set(prev["selection"] + prev["test"])
    )
    discovery_ids, embedding = parts[0], x
    results = {}
    models = {
        method: compile_stack(method, parts, x)
        for method in (("structural",) if DAMPED else ("structural", "incremental"))
    }
    if DAMPED:
        models = {"damped": models["structural"]}
    (HERE / ("damped_splits.json" if DAMPED else "splits.json")).write_text(
        json.dumps(ids) + "\n"
    )
    for method, (info, layers, decoders, tops) in models.items():
        np.savez_compressed(
            HERE / (method + ".npz"),
            heads=np.stack(layers),
            readouts=np.stack(decoders),
        )
        stream = [x[s] for s in parts[3]]
        stats = []
        null_fit = [x[s] for s in parts[1]]
        null_test = stream
        for d, row in enumerate(info):
            if d:
                stream = advance(stream, layers[d - 1], scale(d - 1))
                null_fit = list(map(norm, null_fit))
                null_test = list(map(norm, null_test))
            null_w = fit(moments(null_fit, parts[1], len(x)))
            null = evaluate(null_test, parts[3], null_w)[0]
            st = evaluate(stream, parts[3], decoders[d])[0]
            stats.append(st)
            row.update(
                test=scores(st),
                normalization=scores(null),
                vs_normalization=compare(st, null),
                generations=[
                    raw_generation(tok, x, layers[:d], decoders[d], p) for p in PROMPTS
                ],
            )
            if d:
                row["vs_previous"] = compare(st, stats[d - 1])
            if d > 1:
                row["vs_one"] = compare(st, stats[1])
            print(method, d, row["test"], flush=True)
        del null_fit, null_test, stream
        results[method] = {"depths": info}
        (HERE / (method + ".json")).write_text(
            json.dumps(results[method], indent=2) + "\n"
        )
        with ProcessPoolExecutor(max_workers=3) as executor:
            controls = list(
                executor.map(
                    control,
                    [
                        (seed, discovery_ids, embedding, tops, layers)
                        for seed in range(610, 620)
                    ],
                )
            )
        results[method]["shuffles"] = dict(zip(range(610, 620), controls))
        (HERE / (method + ".json")).write_text(
            json.dumps(results[method], indent=2) + "\n"
        )
    timing = {
        "seconds": time.monotonic() - start,
        "parent_peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "max_child_mib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
    }
    (HERE / ("damped_timing.json" if DAMPED else "timing.json")).write_text(
        json.dumps(timing, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
