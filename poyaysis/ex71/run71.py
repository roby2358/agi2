"""Run the ex70 protocol with new proposals and fresh data."""

import sys
import json
import resource
import time
from itertools import islice
from concurrent.futures import ProcessPoolExecutor
from recurrence import HERE, np, propose, randomized
from online import Batch, fit, indexed_stream, errors, update, evaluate

CACHE = HERE / "cache"
SEEDS = (710, 711, 712)
ARMS = (
    "token",
    "uniform",
    "surprise",
    "recurring",
    "matched",
    "random",
    "uniform_random",
)


def train(mode, seed, rounds):
    start = time.monotonic()
    cpu = time.process_time()
    data = indexed_stream(seed, HERE)
    history = list(islice(data, 200))
    heads = []
    w = fit(history, heads)
    traces = []
    for rnd in range(1, rounds + 1):
        scan = Batch(list(islice(data, 80)))
        z = scan.features(heads)
        loss = errors(z, scan.y, w)
        path = CACHE / f"proposals_{seed}_{rnd}.json"
        log = json.loads(path.read_text()) if mode in ("matched", "random") else {}
        candidates, signals = propose(
            "uniform" if mode == "uniform_random" else mode,
            seed,
            rnd,
            scan,
            z,
            w,
            loss,
            log,
        )
        if mode == "recurring":
            path.write_text(json.dumps(log))
        if mode == "uniform_random":
            candidates = randomized(candidates, seed * 100 + rnd)
        val = Batch(list(islice(data, 20)))
        heads, record = update(history, scan, val, heads, candidates)
        history = (history + scan.rows + val.rows)[-200:]
        w = fit(history, heads)
        record.update(signals, scan=float(loss.mean()), positions=len(loss))
        traces.append(record)
        if rnd in (3, 23, 48):
            record.update(
                wall=time.monotonic() - start,
                cpu=time.process_time() - cpu,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )
            print(seed, mode, rnd, len(heads), round(record["wall"], 2), flush=True)
    return history, heads, w, traces, data


def run(mode, seed, rounds):
    history, heads, w, trace, data = train(mode, seed, rounds)
    if rounds != 48:
        return
    name = f"{mode}_{seed}"
    np.savez(CACHE / f"{name}.npz", w=w, heads=json.dumps(heads))
    paired, removal = evaluate(data, history, heads, w)
    np.save(CACHE / f"{name}.npy", paired)
    (CACHE / f"{name}.json").write_text(
        json.dumps({"trace": trace, "removal": removal})
    )
    print(name, "tested", paired.sum(axis=0)[:3] / paired[:, 3].sum(), flush=True)


def main():
    if sys.argv[1] == "pilot":
        for mode in ("recurring", "matched", "random"):
            run(mode, 710, 3)
        return
    if sys.argv[1] == "extra":
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, ["uniform_random"] * 3, SEEDS, [48] * 3))
        return
    assert sys.argv[1] == "full"
    with ProcessPoolExecutor(max_workers=12) as pool:
        jobs = [pool.submit(run, mode, seed, 48) for seed in SEEDS for mode in ARMS[:4]]
        for job in jobs:
            job.result()
        controls = [
            pool.submit(run, mode, seed, 48) for seed in SEEDS for mode in ARMS[4:]
        ]
        for job in controls:
            job.result()


if __name__ == "__main__":
    main()
